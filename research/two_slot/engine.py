"""PICK-001 の計算。合図と決済は本体(src/)をそのまま使う。PLAN.md を参照。"""
import math, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.exits import find_exit          # noqa: E402
from src.indicators import prepare       # noqa: E402
from src.config import MIN_TURNOVER_OKU  # noqa: E402

PERIODS = {"探索": ("2017-11-01", "2021-12-30"), "確認": ("2022-01-04", "2024-09-20"), "参考": ("2024-09-24", "2026-09-18")}
RANKS = {"P1": ("atr_pct", 1), "P2": ("max20", 1), "P3": ("turnover", 1), "P4": ("rel5", 1), "P5": ("dist_ma200", -1)}
DAYS = ["D1", "D2"]


def build(raw, sector, etf):
    """raw: 銘柄→日足(Close は分割調整済み、Unadj は当時の実際の終値)。戻り値: 合図の表(1行1取引)、終値の表。"""
    pre = {t: p for t, d in raw.items() if (p := prepare(d)) is not None}
    close = pd.DataFrame({t: p["c"] for t, p in pre.items()}).sort_index()
    cal = close.index[close.notna().sum(axis=1) >= 0.5 * len(pre)]
    close = close.reindex(cal)
    r5 = close / close.shift(5) - 1
    sec = pd.Series(sector).reindex(close.columns)
    rel5 = r5 - r5.T.groupby(sec).transform("mean").T
    bad, rows, n = [], [], pd.Series(0, index=cal)
    for t, p in pre.items():
        p = p[p.index.isin(cal)]
        o, h, l, c, atr = (p[k].to_numpy() for k in ("o", "h", "l", "c", "atr"))
        max20 = (p["c"].pct_change() * 100).rolling(20).max().to_numpy()
        ok = ((p["mask"] > 0) & (p["atr"] > 0) & (p["turnover"] >= MIN_TURNOVER_OKU)).to_numpy()
        unadj, rel = raw[t]["Unadj"].reindex(p.index).to_numpy(), rel5[t].reindex(p.index).to_numpy()
        jump = p["c"].pct_change().abs().gt(.35).cumsum().to_numpy()
        busy = -1
        for i in np.flatnonzero(ok):
            if i <= busy:                # 記録と同じ: 前の合図が決済されるまで、同じ銘柄の合図は数えない
                continue
            n[p.index[i]] += 1           # 決済がまだの合図も数える
            x = find_exit(o, h, l, c, atr[i], i)
            if x["status"] != "done":
                busy = len(c) if x["status"] == "open" else busy
                continue
            busy = x["exit_i"]
            if jump[busy] > jump[max(i - 20, 0)]:       # 1日±35%超は値幅制限から見てデータの誤りとみなす
                bad.append((t, p.index[i].date())); continue
            r = p.iloc[i]
            rows.append((t, p.index[i], p.index[x["entry_i"]], p.index[x["exit_i"]], (x["exit_px_open"] / x["entry"] - 1) * 100,
                         r["atr_pct"], max20[i], r["turnover"], rel[i], r["dist_ma200"], unadj[i]))
    s = pd.DataFrame(rows, columns=["ticker", "sig", "entry", "exit", "ret", "atr_pct", "max20", "turnover", "rel5", "dist_ma200", "px"])
    print("データの誤りとみなして外した取引", len(bad), bad[:10])
    d2 = n >= n.rolling(250, min_periods=120).quantile(0.8)
    e = etf.reindex(cal).ffill()
    s["D1"], s["D2"] = s["sig"].map(e < e.rolling(200).mean()), s["sig"].map(d2)
    return s.sort_values(["sig", "ticker"]).reset_index(drop=True), close, e


def nw(y, X, lag=20):
    """最後の列の係数と、片側 p(係数>0)。"""
    y, X = np.asarray(y, float), np.asarray(X, float)
    XtX = np.linalg.inv(X.T @ X); b = XtX @ X.T @ y
    u = X * (y - X @ b)[:, None]; S = u.T @ u
    for k in range(1, min(lag, len(y) - 1) + 1):
        g = u[k:].T @ u[:-k]; S += (1 - k / (lag + 1)) * (g + g.T)
    se = math.sqrt(max((XtX @ S @ XtX)[-1, -1], 1e-18)); z = b[-1] / se
    return b[-1], 0.5 * math.erfc(z / math.sqrt(2))


def pick(s, name):
    """取引ごとの比較で、その選び方が選ぶ取引。"""
    if name in RANKS:
        col, sg = RANKS[name]
        return s.assign(k=s[col] * sg).sort_values(["sig", "k", "ticker"], na_position="last").groupby("sig").head(2)
    return s[s[name]]


def trade_test(s, name):
    day = s.groupby("sig")["ret"].mean()
    if name in RANKS:
        d = (pick(s, name).groupby("sig")["ret"].mean() - day)[s.groupby("sig").size() > 2]
        return nw(d, np.ones((len(d), 1)))
    f = s.groupby("sig")[name].first().astype(float)
    return nw(day, np.c_[np.ones(len(f)), f]) if 0 < f.sum() < len(f) else (np.nan, 1.0)


class Book:
    """2枠の再現。建て方は src/report.py と同じ(資産の50%、下落に応じて減らす)。毎日の終値で評価。"""
    def __init__(self, s, close, start, end, cost=0.2, slots=2):
        self.s, self.cost, self.slots = s.reset_index(drop=True), cost, slots
        c = close.loc[start:end].ffill()
        self.days, self.px = c.index, c.to_numpy()
        pos = {d: i for i, d in enumerate(c.index)}; col = {t: i for i, t in enumerate(c.columns)}
        self.tk = self.s["ticker"].map(col).to_numpy(); self.ex = self.s["exit"].map(pos).to_numpy()
        self.ret = self.s["ret"].to_numpy(); en = self.s["entry"].map(pos).to_numpy()
        self.by = [[] for _ in c.index]
        for k, e in enumerate(en):
            self.by[e].append(k)

    def run(self, key, offset=0):
        cap, peak, dd, pos, n = 1.0, 1.0, 0.0, [], 0
        eq = np.ones(len(self.days))
        for d in range(offset, len(self.days)):
            for p in sorted([p for p in pos if self.ex[p[0]] <= d], key=lambda p: self.ex[p[0]]):
                cap += p[1] * (self.ret[p[0]] - self.cost) / 100; peak = max(peak, cap); dd = cap / peak - 1
            pos = [p for p in pos if self.ex[p[0]] > d]
            if len(pos) < self.slots and self.by[d]:
                held = {self.tk[p[0]] for p in pos}
                w = 0.5 * (1 if dd > -.05 else .85 if dd > -.10 else .70 if dd > -.15 else .5)
                for k in sorted(self.by[d], key=key.__getitem__):
                    if len(pos) >= self.slots: break
                    if self.tk[k] not in held:
                        pos.append((k, cap * w, self.px[d, self.tk[k]])); held.add(self.tk[k]); n += 1
            eq[d] = cap + sum(z * ((self.px[d, self.tk[k]] / b - 1) * 100 - self.cost / 2) / 100 for k, z, b in pos)
        return eq[-1] - 1, float((eq / np.maximum.accumulate(eq) - 1).min()), n

    def random(self, n=200):
        return np.array([self.run(np.random.RandomState(i).rand(len(self.s)), i % 20) for i in range(n)])

    def ranked(self, name):
        col, sg = RANKS[name]
        k = (self.s[col] * sg).fillna(np.inf).to_numpy()
        return np.array([self.run(k, i) for i in range(20)])


def evaluate(s_all, close, etf, period, names):
    a, b = (pd.Timestamp(x) for x in PERIODS[period])
    s = s_all[(s_all["sig"] >= a) & (s_all["exit"] <= b)]
    def book(q, name, cost=0.2):
        q = q if name is None or name in RANKS else q[q[name]]
        B = Book(q, close, a, b, cost)
        return B.ranked(name) if name in RANKS else B.random()
    rnd = book(s, None); e = etf.loc[a:b]; yrs = (b - a).days / 365.25
    base = {"年数": yrs, "合図": len(s), "平均": s["ret"].mean() - .2, "中央値": s["ret"].median() - .2,
            "無作為5%": np.quantile(rnd[:, 0], .05), "無作為中央": np.median(rnd[:, 0]), "無作為95%": np.quantile(rnd[:, 0], .95),
            "無作為の最大下落": np.median(rnd[:, 1]), "1321": e.iloc[-1] / e.iloc[0] - 1, "1321最大下落": (e / e.cummax() - 1).min()}
    out = []
    for nm in names:
        t = pick(s, nm); diff, p = trade_test(s, nm); r = book(s, nm); r4 = book(s, nm, .4)
        top = t.groupby("ticker")["ret"].sum().nlargest(5).index
        cap5, cap1 = book(s[s["px"] <= 5000], nm), book(s[s["px"] <= 1000], nm)
        out.append({"名": nm, "件数": len(t), "差": diff, "p": p, "平均0.2": t["ret"].mean() - .2, "平均0.4": t["ret"].mean() - .4,
                    "中央値": t["ret"].median() - .2, "上位5銘柄除く": t[~t["ticker"].isin(top)]["ret"].mean() - .2,
                    "2枠": np.median(r[:, 0]), "2枠最小": r[:, 0].min(), "2枠最大": r[:, 0].max(), "2枠最大下落": np.median(r[:, 1]),
                    "2枠0.4": np.median(r4[:, 0]), "無作為での順位": (rnd[:, 0] < np.median(r[:, 0])).mean(),
                    "50万円枠": np.median(cap5[:, 0]), "10万円枠": np.median(cap1[:, 0]),
                    "買える平均": pick(s[s["px"] <= 5000], nm)["ret"].mean() - .2, "2枠の取引数": np.median(r[:, 2])})
    return base, pd.DataFrame(out).set_index("名")


def advance(t):
    q = t[(t["差"] > 0) & (t["平均0.2"] > 0) & (t["2枠"] > 0)].sort_values("p")
    return list(q.index[:3])


def holm(p):
    o, m, run, res = sorted(p, key=p.get), len(p), 0.0, {}
    for i, k in enumerate(o):
        run = max(run, min(1, p[k] * (m - i))); res[k] = run
    return res


def verdict(conf, base, ref):
    h = holm(conf["p"].to_dict())
    return {k: {"1 Holm": h[k] < (.05 if k in RANKS else .02), "2 コスト0.4%": r["平均0.4"] > 0, "3 上位5銘柄除く": r["上位5銘柄除く"] > 0,
                "4 2枠": r["無作為での順位"] >= .95 and r["2枠"] > base["1321"] and r["2枠最大下落"] >= -.30,
                "5 50万円枠": r["買える平均"] > 0 and r["50万円枠"] > 0,
                "6 参考期間": ref.loc[k, "差"] > 0 and ref.loc[k, "平均0.2"] > 0} for k, r in conf.iterrows()}
