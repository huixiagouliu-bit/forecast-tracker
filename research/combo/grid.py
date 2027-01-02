"""COMBO-001 の総当たり。PLAN.md を参照。

  python research/combo/grid.py yahoo 株価のフォルダ       下見(two_slot/fetch.py の保存先)
  python research/combo/grid.py pc [data_std のフォルダ]   本番(テンのPC。途中で止めても同じ行で続きから)
"""
import itertools, json, shutil, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / k) for k in ("two_slot", "avoid", "value")]
from engine import ROOT, holm, nw  # noqa: E402,F401
from avoid import LAST, book, trades  # noqa: E402
import pc  # noqa: E402

PER = {"探索": ("2017-11-01", "2021-12-30"), "確認": ("2022-01-04", LAST)}
TRIG = ["BB", "IBS", "EV", "FZ", "D5", "R2", "H60"]
PRICE = ["up", "near", "calm", "nolot", "quiet", "rel", "thin", "mup", "mweak", "recent"]
FUND = ["val", "grow", "rev", "safe", "cash"]
TP, SL, HOLD = (None, 4.0), (1.5, 3.0, None), (5, 15, 40)
EX = [(a, b, c) for a in range(2) for b in range(3) for c in range(3)]
BLOCK, REPS, MAXH = 40, 500, 40
pd.set_option("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.4f}".format)


def frame(o, h, l, c, raw, va):
    """1銘柄の、その日の終値までの指標。値のない日は除いて渡す。"""
    pcl = c.shift(1); tr = pd.concat([h - l, (h - pcl).abs(), (l - pcl).abs()], axis=1).max(axis=1)
    m20, s20, m200, v20 = c.rolling(20).mean(), c.rolling(20).std(), c.rolling(200).mean(), va.rolling(20).mean()
    lo = m20 - 2 * s20; ev = (va > v20.shift(1) * 3) & (c / pcl - 1 >= .03); d = c.diff()
    u, w = d.clip(lower=0).rolling(2).mean(), (-d.clip(upper=0)).rolling(2).mean()
    x = {"o": o, "h": h, "l": l, "c": c, "atr": tr.rolling(14).mean(), "raw": raw}
    x["ok"] = (raw >= 100) & (raw <= 5000) & (v20 >= 1e8) & (x["atr"] > 0) & m200.notna()
    x["BB"] = ((l <= lo * 1.02).rolling(4).max() > 0) & (c > lo); x["IBS"] = ((c - l) <= .1 * (h - l)) & (h > l); x["EV"] = ev
    x["FZ"] = x["BB"] | x["IBS"] | ev; x["ret5"] = c / c.shift(5) - 1; x["D5"] = x["ret5"] <= -.05
    x["R2"] = (u < .1 * (u + w)) & (u + w > 0); x["H60"] = c > pcl.rolling(60).max()
    x["up"] = (c > m200) & (m200 > m200.shift(20)); x["near"] = c >= .9 * c.rolling(250, min_periods=200).max()
    x["quiet"] = va < 1.5 * v20.shift(1); x["recent"] = c > pcl.where(ev).ffill(limit=20).shift(1)     # 大きな買いの前の日の終値より上
    x["atrp"], x["max20"], x["v20"] = x["atr"] / c, (c / pcl - 1).rolling(20).max(), v20
    return pd.DataFrame(x)


def exits(o, h, l, c, atr, i, dead):
    """合図の位置 i(配列)ごとに、18通りの売り方の (損益%, 売る位置)。決済まで届かないものは NaN・-1。dead: 途中で上場廃止。"""
    n, e = len(c), i + 1; ret, pos = np.full((len(i), 18), np.nan, "f4"), np.full((len(i), 18), -1, "i4")
    for a, tp in enumerate(TP):
        for b, sl in enumerate(SL):
            up = c[e] + tp * atr[i] if tp else np.full(len(i), np.inf); dn = c[e] - sl * atr[i] if sl else np.full(len(i), -np.inf)
            at, px = np.full(len(i), 10 ** 6), np.full(len(i), np.nan)
            if tp or sl:
                for k in range(1, MAXH + 1):
                    q = e + k; g = np.flatnonzero((q < n) & (at == 10 ** 6))
                    if not len(g): break
                    z = q[g]; hit = (l[z] <= dn[g]) | (h[z] >= up[g]); g, z = g[hit], z[hit]
                    px[g] = np.where((o[z] <= dn[g]) | (o[z] >= up[g]), o[z], np.where(l[z] <= dn[g], dn[g], up[g])); at[g] = z
            for d, H in enumerate(HOLD):
                t = e + H; early = at <= t; end = np.minimum(t, n - 1) if dead else t; fin = early | (end < n) & (end > e)
                s, p = np.where(early, at, end), np.where(early, px, c[np.minimum(end, n - 1)]); j = a * 9 + b * 3 + d
                ret[fin, j], pos[fin, j] = ((p / c[e] - 1) * 100)[fin], s[fin]
    return ret, pos


def sets(filters):
    """(合図, 絞り込みの組) の一覧と、絞り込みを1つ外した組の番号。"""
    S = [(t, f) for t in range(len(TRIG)) for n in range(4) for f in itertools.combinations(range(len(filters)), n)]; ix = {s: i for i, s in enumerate(S)}
    less = np.full((len(S), 3), -1)
    for i, (t, f) in enumerate(S):
        for k in range(len(f)): less[i, k] = ix[t, f[:k] + f[k + 1:]]
    return S, less


NEAR = [[j for j, y in enumerate(EX) if sum(abs(p - q) for p, q in zip(x, y)) == 1] for x in EX]


def score(t, less):
    """自分の t と、近い組み合わせの t の中央値の、小さいほう。"""
    nb = [np.stack([t[:, n[k]] if k < len(n) else np.full(len(t), np.nan, t.dtype) for n in NEAR], axis=1) for k in range(max(map(len, NEAR)))]
    nb += [np.where((less[:, k] >= 0)[:, None], t[less[:, k]], np.nan) for k in range(3)]
    v = np.sort(np.stack(nb), axis=0); n = np.isfinite(v).sum(axis=0); a = np.maximum((n - 1) // 2, 0), np.maximum(n // 2, 0)
    med = (np.take_along_axis(v, a[0][None], 0)[0] + np.take_along_axis(v, np.minimum(a[1], len(nb) - 1)[None], 0)[0]) / 2
    return np.where(n > 0, np.minimum(t, med), np.nan)


def search(E, net, day, days_n, filters, say, seed=1):
    """E: 名前→合図ごとの真偽。net: (合図, 18) のコスト後の上乗せ。"""
    S, less = sets(filters); nb = (days_n + BLOCK - 1) // BLOCK; blk = np.minimum(np.arange(days_n) // BLOCK, nb - 1)
    A, C = np.zeros((len(S), 18, nb), "f4"), np.zeros((len(S), nb), "f4"); cnt = np.zeros((len(S), 2), int); began = time.time(); cols = [net[:, j] for j in range(18)]
    for i, (t, f) in enumerate(S):
        m = E[TRIG[t]]
        for k in f: m = m & E[filters[k]]
        q = np.flatnonzero(m); cnt[i, 0] = len(q)
        if len(q) < 300: continue
        dq = day[q]; n = np.bincount(dq, minlength=days_n); on = n > 0; cnt[i, 1] = on.sum(); C[i] = np.bincount(blk[on], minlength=nb); w = np.maximum(n, 1)
        for j in range(18): A[i, j] = np.bincount(blk, np.bincount(dq, cols[j][q], minlength=days_n) / w, minlength=nb)
        if i % 500 == 499: say(f"  総当たり {(i + 1) * 18:,}/{len(S) * 18:,}  残り約{(time.time() - began) / (i + 1) * (len(S) - i - 1) / 60:.1f}分")
    good = (cnt[:, 0] >= 300) & (cnt[:, 1] >= 80) & ((C > 0).sum(axis=1) >= 15); N = np.maximum(C.sum(axis=1), 1)
    mean = A.sum(axis=2) / N[:, None]; Z = A - mean[:, :, None] * C[:, None, :]
    def tval(s):                                                         # s: まとまりごとの合計
        m = s.sum(axis=2) / N[:, None]; r = np.sqrt((s * s).sum(axis=2) - 2 * m * np.einsum("ijk,ik->ij", s, C) + m * m * (C * C).sum(axis=1)[:, None])
        return np.where(good[:, None] & (r > 0), m * N[:, None] / np.where(r > 0, r, 1), np.nan).astype("f4")
    t = tval(A); sc = score(t, less); rng = np.random.default_rng(seed); top = np.empty(REPS)
    for r in range(REPS):
        top[r] = np.nanmax(score(tval(Z * rng.choice(np.array([-1, 1], "f4"), nb)), less))
        if r % 100 == 99: say(f"  偶然の最高 {r + 1}/{REPS}")
    return S, cnt, good, mean, t, sc, top


def name(s, filters, j=None):
    n = "+".join([TRIG[s[0]], *(filters[k] for k in s[1])])
    return n if j is None else n + " / 利確{} 損切{} {}日".format(*[("なし" if v is None else f"{v:g}ATR") for v in (TP[EX[j][0]], SL[EX[j][1]])], HOLD[EX[j][2]])


def run(get, n_stock, cal, etf, sector, fund, work, say, clean):
    """get(番号) → (コード, o, h, l, c, raw, va の Series, 途中で消えたか) か None。fund: None か (日→更新の番号, 条件の表)。"""
    T = len(cal); filters = PRICE + (FUND if fund else []); pos = {d: i for i, d in enumerate(cal)}; lab = sorted(set(map(str, sector.values()))) + ["?"]; num = {k: i for i, k in enumerate(lab)}
    X = {k: np.lib.format.open_memmap(work / f"x_{k}.npy", mode="w+", dtype="f4", shape=(T, n_stock)) for k in ("atrp", "max20", "v20")}
    ss, sn, rs, rn = np.zeros((T, len(lab))), np.zeros((T, len(lab))), np.zeros(T), np.zeros(T); began = time.time()
    for j in range(n_stock):                                             # 1回目: その日の順位と平均に要る値
        g = get(j)
        if g is None: continue
        x = frame(*g[1:7]); at = np.array([pos[d] for d in x.index]); ok = x["ok"].to_numpy()
        for k in X: a = np.full(T, np.nan, "f4"); a[at[ok]] = x[k].to_numpy()[ok]; X[k][:, j] = a
        r5 = x["ret5"].to_numpy(); q = ok & np.isfinite(r5); z = num.get(str(sector.get(g[0], "?")), num["?"]); ss[at[q], z] += r5[q]; sn[at[q], z] += 1
        r = (x["c"] / x["c"].shift(1) - 1).clip(-.35, .35).to_numpy() if clean else (x["c"] / x["c"].shift(1) - 1).to_numpy(); q = np.r_[False, ok[:-1]] & np.isfinite(r); rs[at[q]] += r[q]; rn[at[q]] += 1
        if j % 500 == 499: say(f"  指標(1/2) {j + 1}/{n_stock}銘柄  残り約{(time.time() - began) / (j + 1) * (n_stock - j - 1) / 60:.1f}分")
    med = {}
    for k, a in X.items():
        v = np.full(T, np.nan)
        for s in range(0, T, 200):
            b = np.asarray(a[s:s + 200]); has = np.isfinite(b).any(axis=1); v[s:s + 200][has] = np.nanmedian(b[has], axis=1)
        med[k] = v
    sec = ss / np.where(sn > 0, sn, np.nan); ew = np.cumprod(1 + rs / np.maximum(rn, 1)); ef = etf.reindex(cal).ffill(); ev = ef.to_numpy(float)
    mup, m200 = (ef > ef.rolling(200).mean()).to_numpy(), ef.rolling(200).mean().notna().to_numpy()
    E = {k: [] for k in TRIG + filters}; ev_s, ev_d, ev_p, codes = [], [], [], {}; fr, fx = open(work / "ret.bin", "wb"), open(work / "out.bin", "wb")      # 大きい表はディスクに置く
    began = time.time(); start = pos[next(d for d in cal if d >= pd.Timestamp(PER["探索"][0]))]; bad = 0
    for j in range(n_stock):                                             # 2回目: 合図と、18通りの売り方
        g = get(j)
        if g is None: continue
        x = frame(*g[1:7]); at = np.array([pos[d] for d in x.index]); trig = x[["FZ", "D5", "R2", "H60"]].any(axis=1)
        i = np.flatnonzero((x["ok"] & trig).to_numpy() & (at >= start)); i = i[i + 2 < len(x)]
        o, h, l, c, atr = (x[k].to_numpy(float) for k in ("o", "h", "l", "c", "atr"))
        if clean and len(i):                                             # 1日±35%超はデータの誤り(Yahoo だけ)
            jp = np.cumsum(np.r_[0, np.abs(np.diff(c) / c[:-1]) > .35]); q = jp[np.minimum(i + 1 + MAXH, len(c) - 1)] == jp[np.maximum(i - 20, 0)]; bad += (~q).sum(); i = i[q]
        if not len(i): continue
        r, p = exits(o, h, l, c, atr, i, g[7]); q = np.isfinite(r).all(axis=1); i, r, p = i[q], r[q], p[q]
        if not len(i): continue
        d = at[i]; z = num.get(str(sector.get(g[0], "?")), num["?"]); codes[j] = g[0]; f = x.iloc[i]
        for k in TRIG + ["up", "near", "quiet", "recent"]: E[k].append(f[k].to_numpy(bool))
        E["calm"].append(f["atrp"].to_numpy() <= med["atrp"][d]); E["nolot"].append(f["max20"].to_numpy() <= med["max20"][d]); E["thin"].append(f["v20"].to_numpy() <= med["v20"][d])
        E["rel"].append(f["ret5"].to_numpy() <= sec[d, z] - .03); E["mup"].append(mup[d] & m200[d]); E["mweak"].append(~mup[d] & m200[d])
        if fund:
            u = fund[0][d]
            for k in FUND: E[k].append(np.where(u >= 0, fund[1][k][np.maximum(u, 0), j], False))
        ev_s.append(np.full(len(i), j, "i4")); ev_d.append(np.stack([d, at[i + 1]], 1).astype("i2")); fr.write(np.ascontiguousarray(r, "f4").tobytes()); fx.write(np.ascontiguousarray(at[p], "i2").tobytes()); ev_p.append(f["raw"].to_numpy("f4"))
        if j % 500 == 499: say(f"  指標(2/2) {j + 1}/{n_stock}銘柄  残り約{(time.time() - began) / (j + 1) * (n_stock - j - 1) / 60:.1f}分")
    E = {k: np.concatenate(v) for k, v in E.items()}; fr.close(); fx.close(); stock, D, px = map(np.concatenate, (ev_s, ev_d, ev_p)); ret, out = (np.memmap(work / f, k, "r", shape=(len(stock), 18)) for f, k in (("ret.bin", "f4"), ("out.bin", "i2")))
    stop = max(i for i, d in enumerate(cal) if d <= pd.Timestamp(PER["探索"][1])); ex = np.concatenate([out[a:a + 100000].max(axis=1) for a in range(0, len(out), 100000)]) <= stop; say(f"合図 {len(stock):,}件(探索 {ex.sum():,}件)、データの誤りとみなして外した {bad}件")
    net = np.lib.format.open_memmap(work / "net.npy", mode="w+", dtype="f4", shape=(int(ex.sum()), 18), fortran_order=True); a = 0
    for lo in range(0, len(ex), 100000):
        m = ex[lo:lo + 100000]; b = a + int(m.sum()); net[a:b] = ret[lo:lo + 100000][m] - .2 - (ew[out[lo:lo + 100000][m]] / ew[D[lo:lo + 100000, 1][m]][:, None] - 1) * 100; a = b
    Q = {k: v[ex] for k, v in E.items()}; S, cnt, good, mean, t, sc, top = search(Q, net, D[ex, 0] - start, stop - start + 1, filters, say)
    L = np.array([len(s[1]) for s in S]); fu = np.array([any(k >= len(PRICE) for k in s[1]) for s in S]); say(f"\n【総当たり 探索】{len(S) * 18:,}通り、取引が足りるもの {good.sum() * 18:,}通り")
    say("上乗せ(コスト後・%)  絞り込みの数ごと: " + "、".join(f"{n}個 平均{np.mean(mean[good & (L == n)]):+.3f} プラス{np.mean(mean[good & (L == n)] > 0):.0%}" for n in range(4) if (good & (L == n)).any()))
    ix = {s: i for i, s in enumerate(S)}; eff = {}
    for k, nm in enumerate(filters):                                     # その部品を足したときの平均の変化
        a = [(i, ix[s[0], tuple(v for v in s[1] if v != k)]) for i, s in enumerate(S) if k in s[1]]; a = [p for p in a if good[p[0]] and good[p[1]]]
        if a: eff[nm] = float(np.mean([mean[p].mean() - mean[q].mean() for p, q in a]))
    say("部品を足したときの変化(%): " + "、".join(f"{k}{v:+.2f}" for k, v in sorted(eff.items(), key=lambda z: -z[1])))
    say("売り方ごとの平均(%): " + "、".join(f"利確{'なし' if TP[a] is None else '4'}損切{SL[b] or 'なし'}期限{HOLD[c]}:{mean[good, j].mean():+.2f}" for j, (a, b, c) in enumerate(EX)))
    adj = lambda s: (1 + (top >= s).sum()) / (1 + REPS)  # noqa: E731
    say(f"偶然の最高点: 中央値 {np.median(top):.2f}、上位5% {np.quantile(top, .95):.2f} / 本物の最高点 {np.nanmax(sc):.2f}(直した p={adj(np.nanmax(sc)):.3f})")
    order = np.argsort(-np.nan_to_num(sc.ravel(), nan=-99))[:200]; order = [o for o in order if np.isfinite(sc.ravel()[o])]
    for o in order[:5]: i, j = divmod(int(o), 18); say(f"  上位 {name(S[i], filters, j)}  点数{sc[i, j]:.2f} t{t[i, j]:.2f} 上乗せ{mean[i, j]:+.2f}% 合図{cnt[i, 0]:,}件・{cnt[i, 1]}日")
    def mask(i):
        m = E[TRIG[S[i][0]]].copy()
        for k in S[i][1]: m &= E[filters[k]]
        return m
    def made(m, j):
        """保有中の合図を除いた取引の表(両方の期間)。銘柄ごとに日付順に並んでいる。"""
        w = np.flatnonzero(m); z = np.asarray(out[w, j]); keep, last, till = [], -1, -1
        for n, (a, d, x) in enumerate(zip(stock[w].tolist(), D[w, 0].tolist(), z.tolist())):
            if a == last and d <= till: continue
            last, till = a, x; keep.append(n)
        w, z = w[keep], z[keep]
        return pd.DataFrame({"ticker": [codes[a] for a in stock[w].tolist()], "sig": cal[D[w, 0]], "entry": cal[D[w, 1]], "exit": cal[z], "ret": np.asarray(ret[w, j], float), "px": px[w].astype(float)}).sort_values(["sig", "ticker"]).reset_index(drop=True)
    price = {codes[j]: j for j in codes}; cw, ce = pd.Series(ew, index=cal), pd.Series(ev, index=cal)
    def test(s, period, hold):
        a, b = PER[period]; yrs = (pd.Timestamp(b) - pd.Timestamp(a)).days / 365.25; q = s[(s["sig"] >= a) & (s["exit"] <= b)].reset_index(drop=True); r = {"件数": len(q), "買う日": q["sig"].nunique()}
        if len(q) < 30: return r
        for k, v in (("平均との差", cw), ("ETFとの差", ce)): d = (q["ret"] - .2 - (q["exit"].map(v) / q["entry"].map(v) - 1) * 100).groupby(q["sig"]).mean(); r[k], r["p " + k] = nw(d, np.ones((len(d), 1)), max(20, hold))
        w = q.groupby("ticker")["ret"].sum().nlargest(5).index; r |= trades(q) | {"買う日": q["sig"].nunique(), "勝率": (q["ret"] > .2).mean(), "p": max(r["p 平均との差"], r["p ETFとの差"]), "上位5銘柄除く": q.loc[~q["ticker"].isin(w), "ret"].mean() - .2}
        cl = pd.DataFrame({c: get(price[c])[4].astype("f4") for c in sorted(q["ticker"].unique())}).reindex(cal); return r | book(q, cl, a, b, yrs)
    go, seen = [], []
    for n, o in enumerate(order, 1):
        i, j = divmod(int(o), 18); full = mask(i); m = full & ex
        if n % 20 == 0: say(f"  候補 {n}/{len(order)}を確認中")
        if any((m & z).sum() >= .5 * min(m.sum(), z.sum()) for z in seen): continue
        s = made(full, j); p = s[(s["sig"] >= PER["探索"][0]) & (s["exit"] <= PER["探索"][1])]; d = (p["ret"] - .2 - (p["exit"].map(ce) / p["entry"].map(ce) - 1) * 100).groupby(p["sig"]).mean().mean()
        if len(p) < 30 or p["ret"].mean() <= .2 or d <= 0: continue
        e = test(s, "探索", HOLD[EX[j][2]])
        if e["2枠 年平均"] <= 0 or e["2枠 最大下落"] < -.30: continue
        go.append((i, j, s, e)); seen.append(m)
        if len(go) == 5: break
    say("\n確認へ進むもの:", len(go), "本"); gE, gK = ((ce[:b].iloc[-1] / ce[a:].iloc[0]) ** (365.25 / (pd.Timestamp(b) - pd.Timestamp(a)).days) - 1 for a, b in PER.values())
    Tb, V = {}, []
    for n, (i, j, s, e) in enumerate(go, 1):
        c = test(s, "確認", HOLD[EX[j][2]]); pa = adj(sc[i, j]); Tb[f"{n}探索"], Tb[f"{n}確認"] = e, c; say(f"{n}: {name(S[i], filters, j)}  点数{sc[i, j]:.2f} 直した p={pa:.3f}")
        if c["件数"] < 30: V.append(f"{n}: 不合格(取引が少なすぎて判断できない)"); continue
        v = [pa < .05, c["p"] < .005, c["件数"] >= 100 and c["買う日"] >= 40, c["平均"] - .2 > 0 and c["上位5銘柄除く"] > 0, c["2枠 年平均"] > gK, c["2枠 最大下落"] >= -.30 and c["2枠 最悪の年"] >= -.15, c["プラスの回"] >= .8]
        V.append(f"{n}: {'全部の線を満たす' if all(v) else '不合格'}" + "".join(f" {k + 1}{'○' if z else '×'}" for k, z in enumerate(v)))
    if go: say(f"1321 年平均 探索 {gE:.4f} 確認 {gK:.4f}"); say("\n" + pd.DataFrame(Tb).to_string()); say("\n".join(V))
    return {"top": top, "best": np.nanmax(sc), "p": adj(np.nanmax(sc)), "S": S, "sc": sc, "t": t, "mean": mean, "ev": (E, stock, D, ret, out), "go": go}


def yahoo(folder, work, say=print):
    raw = {p.stem: pd.read_pickle(p).loc[:LAST] for p in sorted(Path(folder).glob("*.T.pkl"))}; etf = raw.pop("1321.T")["Adj Close"]
    return from_frames(raw, etf, pd.read_csv(ROOT / "data/universe.csv").set_index("ticker")["sector33"].to_dict(), work, say)


def from_frames(raw, etf, sector, work, say=print):
    G, seen = [], {}
    for t, d in raw.items():
        d = d.dropna(subset=["Open", "High", "Low", "Close", "Adj Close", "Volume"]); f = d["Adj Close"] / d["Close"]
        if len(d) >= 260: G.append((t, d["Open"] * f, d["High"] * f, d["Low"] * f, d["Adj Close"], d["Unadj"], d["Close"] * d["Volume"]))
    n = pd.concat([pd.Series(1, index=g[1].index) for g in G]).groupby(level=0).sum(); cal = pd.DatetimeIndex(n.index[n >= .5 * len(G)]).sort_values()
    G = [(g[0], *(s[s.index.isin(cal)] for s in g[1:]), False) for g in G]; say("銘柄", len(G), "最後の日", cal[-1].date()); work.mkdir(parents=True, exist_ok=True)
    return run(lambda j: G[j], len(G), cal, etf, sector, None, work, say, True)


# ------------------------------------------------ テンのPC
def prepare(root, cache, days):
    """高値・安値も要るので、pc.py とは別に表を作る。続きから動かせる。"""
    cache.mkdir(parents=True, exist_ok=True); (cache / ".gitignore").write_text("*\n"); fc, st = cache / "codes.json", cache / "state.npz"
    if not fc.exists():
        s = set().union(*(pc.stocks(root, d) for d in [days[0], *pc.month_ends(days), days[-1]])); fc.write_text(json.dumps([pc.ETF, *sorted(s - {pc.ETF})]))
    codes = pd.Index(json.loads(fc.read_text())); arr = {}
    for k in ("o", "h", "l", "c", "raw", "va"):
        p = cache / f"{k}.npy"; arr[k] = np.lib.format.open_memmap(p, mode="r+" if p.exists() else "w+", dtype="f4", shape=(len(days), len(codes)))
    t0, A = 0, np.ones(len(codes))
    if st.exists(): z = np.load(st); t0, A = int(z["t"]), z["A"]
    began = time.time()
    for t in range(t0, len(days)):
        b = pc.read(root / "bars" / f"{days[t]}.parquet", ["Code", "O", "H", "L", "C", "Va", "AdjFactor"]); j = codes.get_indexer(b["Code"].astype(str)); g = j >= 0; v = {}
        for k in ("O", "H", "L", "C", "Va", "AdjFactor"): v[k] = np.full(len(codes), np.nan); v[k][j[g]] = pc.num(b[k])[g]
        if t and days[t - 1] < "2020-10-01" < days[t] and (root / "bars/2020-10-01.parquet").exists():
            e = pc.read(root / "bars/2020-10-01.parquet", ["Code", "AdjFactor"])
            for i, x in zip(codes.get_indexer(e["Code"].astype(str)), pc.num(e["AdjFactor"])):
                if i >= 0 and x > 0: A[i] *= x
        A *= np.where(v["AdjFactor"] > 0, v["AdjFactor"], 1.0); good = np.all([v[k] > 0 for k in "OHLC"], axis=0)
        for k in "OHLC": arr[k.lower()][t] = np.where(good, v[k] / A, np.nan)
        arr["raw"][t], arr["va"][t] = np.where(good, v["C"], np.nan), np.nan_to_num(v["Va"])
        if (t + 1) % pc.CHUNK == 0 or t + 1 == len(days):
            for a in arr.values(): a.flush()
            np.savez(cache / "tmp.npz", t=t + 1, A=A); (cache / "tmp.npz").replace(st)
            print(f"  株価(高値・安値) {t + 1}/{len(days)}日  残り約{(time.time() - began) / (t + 1 - t0) * (len(days) - t - 1) / 60:.1f}分", flush=True)
    return codes, arr


def fundamentals(root, codes, days, raw, cache):
    """10営業日ごとの決算の条件。戻り値: 日→更新の番号、条件ごとの (更新, 銘柄) の表。"""
    at = list(range(next(i for i, d in enumerate(days) if d >= "2018-02-28"), len(days), 10)); upd = np.searchsorted(at, np.arange(len(days)), side="right") - 1; keep = cache / "fund.npz"
    if keep.exists(): return upd, dict(np.load(keep))
    f = pc.load_fins(root); T = {k: np.zeros((len(at), len(codes)), bool) for k in FUND}; began = time.time()
    for n, t in enumerate(at):
        d = days[t]; k = pc.known(f, d); u = k.loc[[c for c in codes[np.asarray(raw[t]) >= 100] if c in k.index]]
        v = pc.read(root / "valuation" / f"{d}.parquet", ["Code", "MktCap"]); cap = pd.Series(pc.num(v["MktCap"]) * 1e6, index=v["Code"].astype(str)); cap = cap[~cap.index.duplicated()].reindex(u.index); cap = cap.where(cap > 0)
        q = pd.concat([(u[c] / cap).rank(pct=True) for c in ("fnp", "eq", "cfo")], axis=1); val = q.mean(axis=1).where(q.notna().sum(axis=1) >= 2).rank(pct=True) > 2 / 3; j = codes.get_indexer(u.index)
        for c, x in {"val": val, "grow": u["op_yoy"] > 0, "rev": u["rev"] >= .03, "safe": (u["np"] > 0) & (u["eq"] / u["ta"] >= .4), "cash": (u["np"] > 0) & (u["cfo"] > 0)}.items(): T[c][n, j] = x.to_numpy()
        if n % 20 == 19: print(f"  決算 {n + 1}/{len(at)}  残り約{(time.time() - began) / (n + 1) * (len(at) - n - 1) / 60:.1f}分", flush=True)
    np.savez(cache / "fund_tmp.npz", **T); (cache / "fund_tmp.npz").replace(keep); return upd, T


def sectors(root, days):
    """業種は、いちばん新しい一覧から古いほうへ見て、最初に見つかったもの。"""
    s = {}
    for d in reversed([days[0], *pc.month_ends(days)[::6], days[-1]]):
        m = pc.read(root / "master" / f"{d}.parquet", ["Code", "S33"])
        for c, v in zip(m["Code"].astype(str), m["S33"].astype(str)): s.setdefault(c, v)
    return s


def on_pc(root, cache, out):
    days = pc.business_days(root); codes, arr = prepare(root, cache, days); ix = pd.DatetimeIndex(days); fund = fundamentals(root, codes, days, arr["raw"], cache); L, B = [], {}
    def say(*x):
        s = " ".join(map(str, x)); print(s, flush=True)
        if not s.startswith("  ") or s.startswith("  上位"): L.append(s)
    def get(j):
        if j == 0: return None
        lo = j // 200 * 200
        if B.get("lo") != lo: B.clear(); B.update({k: np.asarray(a[:, lo:lo + 200]) for k, a in arr.items()}, lo=lo)     # 200銘柄ずつ読む
        g = np.isfinite(B["c"][:, j - lo])
        if g.sum() < 260: return None
        return (codes[j], *(pd.Series(B[k][g, j - lo].astype(float), index=ix[g]) for k in ("o", "h", "l", "c", "raw", "va")), bool(np.flatnonzero(g)[-1] < len(days) - 20))
    r = run(get, len(codes), ix, pd.Series(np.asarray(arr["c"][:, 0]).astype(float), index=ix).ffill(), sectors(root, days), fund, cache, say, False)
    out.write_text("\n".join(L) + "\n", encoding="utf-8"); del arr; shutil.rmtree(cache); return r


if __name__ == "__main__":
    H = Path(__file__).resolve().parent
    if sys.argv[1:2] == ["yahoo"]: yahoo(sys.argv[2], H / "cache"); shutil.rmtree(H / "cache")
    elif sys.argv[1:2] == ["pc"]:
        try: on_pc(Path(sys.argv[2] if len(sys.argv) > 2 else "~/stock-research/data_std").expanduser(), H / "cache", H / "result.txt")
        except KeyboardInterrupt: print("\n止めました。同じ行をもう一度貼ると、続きから動きます。")
    else: print(__doc__)
