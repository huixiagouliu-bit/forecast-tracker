"""PICK-001 の追加分(安定型・勝率型)。PLAN.md の「追加」を参照。"""
import numpy as np
import pandas as pd
from engine import PERIODS, RANKS, DAYS, MIN_TURNOVER_OKU, Book, nw, pick, prepare

NEW = ["X1", "X2", "X3", "S1", "S2", "S3", "E1", "E2"]
ETF = "1321.T"


def walk(o, h, l, c, atr, i, tp=None, sl=None, hold=10, out=None):
    """i の翌日の終値で買う。戻り値: (売る日, 値段)。データが足りなければ None。同じ日は損切を先にする。"""
    e = i + 1
    if e >= len(c): return None
    up = c[e] + tp * atr[i] if tp else np.inf
    dn = c[e] - sl * atr[i] if sl else -np.inf
    for k in range(e + 1, min(e + hold, len(c) - 1) + 1):
        if out is not None and k - 1 > e and out[k - 1]: return k, o[k]     # 前日の終値で条件が出た→始値
        if l[k] <= dn: return k, min(o[k], dn)
        if h[k] >= up: return k, max(o[k], up)
        if k == e + hold: return k, c[k]
    return None


def rsi2(c):
    d = c.diff(); u, v = d.clip(lower=0).rolling(2).mean(), (-d.clip(upper=0)).rolling(2).mean()
    return 100 * u / (u + v).where(u + v > 0)


def build_new(raw, raw_etf, close):
    """番号→取引の表。close に 1321 の列を足したものも返す。"""
    cal = close.index
    pre = {t: p[p.index.isin(cal)] for t, d in raw.items() if (p := prepare(d)) is not None}
    atrp = pd.DataFrame({t: p["atr_pct"].where(p["turnover"] >= MIN_TURNOVER_OKU) for t, p in pre.items()}).reindex(cal)
    above = pd.DataFrame({t: p["dist_ma200"] > 0 for t, p in pre.items()}).reindex(cal).eq(True)
    me = np.r_[cal.month[1:] != cal.month[:-1], False]
    low = {"S2": atrp[me].rank(axis=1, method="first") <= 20, "S3": atrp.where(above)[me].rank(axis=1, method="first") <= 20}
    rows = {k: [] for k in NEW}

    def scan(name, t, p, ok, px, **kw):
        o, h, l, c, a = (p[k].to_numpy() for k in ("o", "h", "l", "c", "atr")); busy = -1
        jump = p["c"].pct_change().abs().gt(.35).cumsum().to_numpy()
        for i in np.flatnonzero(ok):
            if i <= busy or not a[i] > 0: continue
            x = walk(o, h, l, c, a, i, **kw)
            if x is None: break
            busy = x[0] if name[0] != "S" or name == "S1" else x[0] - 1
            if jump[x[0]] == jump[max(i - 20, 0)]:
                rows[name].append((t, p.index[i], p.index[i + 1], p.index[x[0]], (x[1] / c[i + 1] - 1) * 100, px[i]))

    for t, p in pre.items():
        px = raw[t]["Unadj"].reindex(p.index).to_numpy(); liq = p["turnover"] >= MIN_TURNOVER_OKU
        sig, over = ((p["mask"] > 0) & liq).to_numpy(), (p["c"] > p["c"].rolling(5).mean()).to_numpy()
        scan("X1", t, p, sig, px, tp=1, sl=3); scan("X2", t, p, sig, px); scan("X3", t, p, sig, px, sl=4, out=over)
        scan("S1", t, p, ((p["dist_ma200"] > 0) & (rsi2(p["c"]) < 10) & liq).to_numpy(), px, sl=4, out=over)
        for k, m in low.items():
            scan(k, t, p, m[t].reindex(p.index, fill_value=False).to_numpy(), px, hold=20)
    p = prepare(raw_etf); p = p[p.index.isin(cal)]; c = p["c"].to_numpy(); px = np.zeros(len(p))
    scan("E2", ETF, p, ((p["dist_ma200"] > 0) & (rsi2(p["c"]) < 10)).to_numpy(), px, sl=4, out=(p["c"] > p["c"].rolling(5).mean()).to_numpy())
    on, i = (p["dist_ma200"] > 0).to_numpy(), 0
    while i < len(c) - 2:
        if on[i]:
            j = i + 1
            while j < len(c) - 2 and on[j]: j += 1
            rows["E1"].append((ETF, p.index[i], p.index[i + 1], p.index[j + 1], (c[j + 1] / c[i + 1] - 1) * 100, 0.0)); i = j
        i += 1
    cols = ["ticker", "sig", "entry", "exit", "ret", "px"]
    full = close.assign(**{ETF: p["c"].reindex(cal).ffill()})
    return {k: pd.DataFrame(v, columns=cols).sort_values(["sig", "ticker"]).reset_index(drop=True) for k, v in rows.items()}, full


class Curve(Book):
    """Book と同じ売買で、毎日の資産を返す。1枠・全額にもできる。"""
    def __init__(self, *a, full=False, **k):
        super().__init__(*a, slots=1 if full else 2, **k); self.unit = 2.0 if full else 1.0

    def curve(self, key, offset=0):
        cap, peak, dd, pos, eq = 1.0, 1.0, 0.0, [], np.ones(len(self.days)); inv = np.zeros(len(self.days), bool)
        for d in range(offset, len(self.days)):
            for p in sorted([p for p in pos if self.ex[p[0]] <= d], key=lambda p: self.ex[p[0]]):
                cap += p[1] * (self.ret[p[0]] - self.cost) / 100; peak = max(peak, cap); dd = cap / peak - 1
            inv[d] = bool(pos); pos = [p for p in pos if self.ex[p[0]] > d]
            if len(pos) < self.slots and self.by[d]:
                held = {self.tk[p[0]] for p in pos}; w = .5 * self.unit * (1 if dd > -.05 else .85 if dd > -.10 else .70 if dd > -.15 else .5)
                for k in sorted(self.by[d], key=key.__getitem__):
                    if len(pos) >= self.slots: break
                    if self.tk[k] not in held:
                        pos.append((k, cap * w, self.px[d, self.tk[k]])); held.add(self.tk[k])
            eq[d] = cap + sum(z * ((self.px[d, self.tk[k]] / b - 1) * 100 - self.cost / 2) / 100 for k, z, b in pos)
        return eq, inv


def stats(eq, inv, days):
    s = pd.Series(eq, index=days); mm = s.groupby(days.to_period("M")).last(); yy = s.groupby(days.year).last()
    rm, ry = mm / mm.shift(fill_value=1.0) - 1, yy / yy.shift(fill_value=1.0) - 1
    act = pd.Series(inv, index=days).groupby(days.to_period("M")).any()
    return eq[-1] - 1, float((eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min()), float(ry.min()), float((rm[act] > 0).mean()), float(np.mean(inv))


def evaluate_stable(s_old, new, full, etf, period, names):
    a, b = (pd.Timestamp(x) for x in PERIODS[period]); out = []
    for nm in names:
        s = new[nm] if nm in new else s_old
        s = s[(s["sig"] >= a) & (s["exit"] <= b)].reset_index(drop=True)
        if nm == "E1":                                     # 期間の始めに持っている分は、初日に買ったことにする。終わりは最終日で区切る
            s = clip_e1(new["E1"], full[ETF], a, b)
        if nm in DAYS: s = s[s[nm]].reset_index(drop=True)
        t = pick(s, nm) if nm in RANKS else s
        B = Curve(s, full, a, b, full=nm[0] == "E")
        if nm in RANKS:
            key = (s[RANKS[nm][0]] * RANKS[nm][1]).fillna(np.inf).to_numpy(); runs = [B.curve(key, i) for i in range(20)]
        elif nm[0] == "E": runs = [B.curve(np.zeros(len(s)))]
        else: runs = [B.curve(np.random.RandomState(i).rand(len(s)), i % 20) for i in range(200)]
        st = np.array([stats(*r, B.days) for r in runs])
        dr = np.mean([np.diff(r[0]) / r[0][:-1] for r in runs], axis=0)
        m = etf.reindex(B.days).ffill().pct_change().to_numpy()[1:]
        al, p = nw(dr, np.c_[m, np.ones(len(m))])
        best = (t["ticker"].isin(t.groupby("ticker")["ret"].sum().nlargest(5).index) if nm[0] != "E" else t["ret"].rank(ascending=False) <= 3)
        q = np.median(st, axis=0)
        out.append({"名": nm, "件数": len(t), "勝率": (t["ret"] > .2).mean(), "平均0.2": t["ret"].mean() - .2, "平均0.4": t["ret"].mean() - .4,
                    "中央値": t["ret"].median() - .2, "最悪5%": t["ret"].quantile(.05), "上位除く": t[~best]["ret"].mean() - .2,
                    "アルファ年%": al * 245 * 100, "p": p, "2枠": q[0], "2枠5%": np.quantile(st[:, 0], .05), "2枠95%": np.quantile(st[:, 0], .95),
                    "最大下落": q[1], "最悪の年": q[2], "プラスの月": q[3], "持つ日": q[4], "プラスの回": (st[:, 0] > 0).mean()})
    return pd.DataFrame(out).set_index("名")


def clip_e1(s, px, a, b):
    px = px.loc[a:b]; r = []
    for x in s.itertuples():
        en, ex = max(x.entry, px.index[0]), min(x.exit, px.index[-1])
        if en < ex: r.append((ETF, en, en, ex, (px[ex] / px[en] - 1) * 100, 0.0))
    return pd.DataFrame(r, columns=s.columns)


def advance_stable(t):
    q = t[(t["アルファ年%"] > 0) & (t["平均0.2"] > 0) & (t["2枠"] > 0) & (t["最大下落"] >= -.25)].sort_values("p")
    return list(q.index[:3])


def verdict_stable(c, ref, h):
    return {k: {"1 Holm": h["安定" + k] < .05, "2 コスト0.4%": r["平均0.4"] > 0, "3 上位除く": r["上位除く"] > 0,
                "4 安定": r["最大下落"] >= -.20 and r["最悪の年"] >= -.10 and r["プラスの月"] >= .55, "5 9割の回": r["プラスの回"] >= .9,
                "6 参考期間": ref.loc[k, "アルファ年%"] > 0 and ref.loc[k, "平均0.2"] > 0} for k, r in c.iterrows()}
