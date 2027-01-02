"""PARTS-001。 python research/parts/parts.py 株価のフォルダ(two_slot/fetch.py の保存先)"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "two_slot"), str(R / "avoid")]
from engine import MIN_TURNOVER_OKU, find_exit, holm, nw, prepare  # noqa: E402
from avoid import LAST, PER, book, trades  # noqa: E402

pd.set_option("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.4f}".format)
EXITS = {"base": (4.0, 1.5), "T": (None, 1.5), "S": (4.0, None)}
COLS = ["ticker", "sig", "entry", "exit", "ret", "mask"]


def walk(o, h, l, c, atr, i, tp, sl, hold=15):
    """src/exits.py の exit_px_open と同じ約定。tp・sl は None で外せる。"""
    e = i + 1
    if e >= len(c): return None
    up, dn = c[e] + atr * tp if tp else np.inf, c[e] - atr * sl if sl else -np.inf
    for k in range(e + 1, min(e + hold, len(c) - 1) + 1):
        if l[k] <= dn or h[k] >= up:
            return k, o[k] if o[k] <= dn or o[k] >= up else dn if l[k] <= dn else up
        if k == e + hold: return k, c[k]
    return None


def collect(raw):
    """戻り値: 売り方ごとの全部の合図(重なりも数える)、保有中を除いた取引(形ごと)、対照群、終値。"""
    pre = {t: p for t, d in raw.items() if (p := prepare(d)) is not None}
    close = pd.DataFrame({t: p["c"] for t, p in pre.items()}).sort_index(); cal = close.index[close.notna().sum(axis=1) >= .5 * len(pre)]; close = close.reindex(cal)
    full, chain, pool, A = {k: [] for k in EXITS}, {k: [] for k in ("凍結", "B", "I", "E", "T", "S")}, {}, {}
    n_bad = 0
    for t, p in pre.items():
        p = p[p.index.isin(cal)]; a = A[t] = [p[k].to_numpy() for k in ("o", "h", "l", "c", "atr")] + [p.index, p["c"].pct_change().abs().gt(.35).cumsum().to_numpy()]
        ok = ((p["atr"] > 0) & (p["turnover"] >= MIN_TURNOVER_OKU)).to_numpy(); m = p["mask"].to_numpy()
        for i in np.flatnonzero(ok & (m == 0)): pool.setdefault(p.index[i], []).append((t, i))
        got = {k: {} for k in EXITS}
        for i in np.flatnonzero(ok & (m > 0)):
            for k, x in EXITS.items():
                r = trade(t, a, i, x, m[i]); got[k][i] = r
                if r is not None and r[0] is not None: full[k].append(r[0])
                n_bad += r is not None and r[0] is None
        for nm, ex, bit in (("凍結", "base", 7), ("B", "base", 1), ("I", "base", 2), ("E", "base", 4), ("T", "T", 7), ("S", "S", 7)):
            busy = -1
            for i, r in got[ex].items():
                if not m[i] & bit or i <= busy: continue
                if r is None: break
                busy = r[1]
                if r[0] is not None: chain[nm].append(r[0])
    full = {k: pd.DataFrame(v, columns=COLS) for k, v in full.items()}
    ctl = []
    for d, n in full["base"].groupby("sig").size().items():
        q = sorted(pool.get(d, [])); rng = np.random.RandomState(int(d.strftime("%Y%m%d")))
        for j in rng.choice(len(q), min(n, len(q)), replace=False) if q else []:
            r = trade(q[j][0], A[q[j][0]], q[j][1], EXITS["base"], 0)
            if r is not None and r[0] is not None: ctl.append(r[0])
    print("データの誤りとみなして外した(のべ)", n_bad)
    return full, {k: pd.DataFrame(v, columns=COLS).sort_values(["sig", "ticker"]).reset_index(drop=True) for k, v in chain.items()}, pd.DataFrame(ctl, columns=COLS), close


def trade(t, a, i, x, m):
    """戻り値: None=決済まで届かない、(取引かNone, 売る位置)。None の取引は1日±35%超の動きを含む。"""
    o, h, l, c, atr, ix, jump = a; r = walk(o, h, l, c, atr[i], i, *x)
    if r is None: return None
    return ((t, ix[i], ix[i + 1], ix[r[0]], (r[1] / c[i + 1] - 1) * 100, int(m)) if jump[r[0]] == jump[max(i - 20, 0)] else None), r[0]


def main():
    raw = {p.stem: pd.read_pickle(p).loc[:LAST] for p in sorted(Path(sys.argv[1]).glob("*.T.pkl"))}
    etf = raw.pop("1321.T")["Adj Close"]; full, chain, ctl, close = collect(raw)
    print("最後の日", close.index[-1].date()); inp = lambda s, n: s[(s["sig"] >= PER[n][0]) & (s["exit"] <= PER[n][1])]  # noqa: E731
    D = {}
    key = ["ticker", "sig"]; base = full["base"]
    for n in PER:
        b, k = inp(base, n), inp(ctl, n).groupby("sig")["ret"].mean()
        for nm, bit in (("B", 1), ("I", 2), ("E", 4)): D[nm, n] = (b[b["mask"] & bit > 0].groupby("sig")["ret"].mean() - k).dropna()
        for nm in "TS":
            j = b.merge(inp(full[nm], n), on=key, suffixes=("", "_x")); D[nm, n] = (j["ret"] - j["ret_x"]).groupby(j["sig"]).mean()
    res = {}
    for nm in "BIETS":
        x = pd.concat([D[nm, n] for n in PER]); _, p = nw(x, np.ones((len(x), 1))); res[nm] = {"探索の差": D[nm, "探索"].mean(), "確認の差": D[nm, "確認"].mean(), "日数": len(x), "p両側": 2 * min(p, 1 - p)}
    h = holm({k: v["p両側"] for k, v in res.items()})
    for k, v in res.items():
        up, dn = v["探索の差"] > 0 and v["確認の差"] > 0, v["探索の差"] < 0 and v["確認の差"] < 0
        v["Holm"] = h[k]; v["判定"] = "効いている" if up and h[k] < .05 else "逆効果" if dn and h[k] < .05 else "分からない"
    print("\n差の判定(%)"); print(pd.DataFrame(res).T.to_string())
    for n, (a, b) in PER.items():
        yrs = (pd.Timestamp(b) - pd.Timestamp(a)).days / 365.25; e = etf.loc[a:b]; T = {"対照群": trades(inp(ctl, n))}
        for nm, s in chain.items(): s = inp(s, n).reset_index(drop=True); T[nm] = trades(s) | {"勝率": (s["ret"] > .2).mean()} | book(s, close, a, b, yrs)
        print(f"\n{n} 1321 年平均 {(e.iloc[-1] / e.iloc[0]) ** (1 / yrs) - 1:.4f}"); print(pd.DataFrame(T).to_string())


if __name__ == "__main__": main()
