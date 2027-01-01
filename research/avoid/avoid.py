"""AVOID-001。 python research/avoid/avoid.py 株価のフォルダ(two_slot/fetch.py の保存先)"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "two_slot"))
from engine import ROOT, Book, build, holm, nw, prepare  # noqa: E402
from stable import Curve, stats  # noqa: E402

LAST = "2024-09-20"
PER = {"探索": ("2017-11-01", "2021-12-30"), "確認": ("2022-01-04", LAST)}
RULES = {"A1": ("atr_pct", 1), "A2": ("max20", 1), "A3": ("ret5", -1), "A4": ("ret20", -1), "A5": ("dist_ma200", -1),
         "A6": ("turnover", 1), "A7": ("volx", 1), "A8": ("min20", -1), "A9": ("px", -1), "A10": ("beta", 1)}
pd.set_option("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.4f}".format)


def features(raw, etf):
    m = etf.pct_change(); out = []
    for t, d in raw.items():
        p = prepare(d)
        if p is None: continue
        r = p["c"].pct_change(); x = m.reindex(p.index)
        out.append(pd.DataFrame({"ticker": t, "sig": p.index, "ret5": p["c"] / p["c"].shift(5) - 1, "ret20": p["ret20"], "min20": r.rolling(20).min(),
                                 "volx": p["v"] / p["v"].rolling(20).mean().shift(1), "beta": r.rolling(120).cov(x) / x.rolling(120).var()}))
    return pd.concat(out, ignore_index=True)


def flags(s):
    """外す=True。その日の合図の中の順位だけで決める。"""
    big = s.groupby("sig")["ticker"].transform("size") >= 5
    return pd.DataFrame({k: (s[c] * g).groupby(s["sig"]).rank(pct=True, method="first").gt(.8) & big for k, (c, g) in RULES.items()})


def book(s, close, a, b, yrs):
    B = Curve(s, close, pd.Timestamp(a), pd.Timestamp(b)); q = []
    for i in range(200):
        x = stats(*B.curve(np.random.RandomState(i).rand(len(s)), i % 20), B.days); q.append((*x[:3], (1 + x[0]) ** (1 / yrs) - 1))
    q = np.array(q); m = np.median(q, axis=0)
    return {"2枠 年平均": m[3], "2枠 合計5%": np.quantile(q[:, 0], .05), "2枠 合計": m[0], "2枠 合計95%": np.quantile(q[:, 0], .95), "2枠 最大下落": m[1], "2枠 最悪の年": m[2], "プラスの回": (q[:, 0] > 0).mean()}


def trades(s):
    r = s["ret"]
    return {"件数": len(s), "平均": r.mean() - .2, "中央値": r.median() - .2, "大きな損": (r <= -8).mean(), "大きな利益": (r >= 8).mean(), "下位5%": r.quantile(.05), "最悪": r.min()}


def evaluate(s, F, close, etf, period, names):
    a, b = PER[period]; yrs = (pd.Timestamp(b) - pd.Timestamp(a)).days / 365.25; e = etf.loc[a:b]
    k = (s["sig"] >= a) & (s["exit"] <= b); s, F = s[k].reset_index(drop=True), F[k].reset_index(drop=True)
    rows = {"外さない": trades(s) | book(s, close, a, b, yrs)}
    for n in names:
        f = F[n]; g = s.assign(f=f).groupby(["sig", "f"])["ret"].mean().unstack().dropna()
        d, p = nw(-(g[True] - g[False]), np.ones((len(g), 1)))
        q = s[f]
        rows[n] = trades(s[~f]) | book(s[~f].reset_index(drop=True), close, a, b, yrs) | {
            "外した割合": f.mean(), "外した平均": q["ret"].mean() - .2, "外した大きな損": (q["ret"] <= -8).mean(), "外した大きな利益": (q["ret"] >= 8).mean(), "差": -d, "p": p}
    return {"1321 年平均": (e.iloc[-1] / e.iloc[0]) ** (1 / yrs) - 1, "1321 最大下落": (e / e.cummax() - 1).min()}, pd.DataFrame(rows).T


def main():
    raw = {p.stem: pd.read_pickle(p).loc[:LAST] for p in sorted(Path(sys.argv[1]).glob("*.T.pkl"))}
    etf = raw.pop("1321.T")["Adj Close"]
    s, close, etf = build(raw, pd.read_csv(ROOT / "data/universe.csv").set_index("ticker")["sector33"].to_dict(), etf)
    s = s.merge(features(raw, etf), on=["ticker", "sig"], how="left", validate="1:1"); F = flags(s)
    print("最後の日", close.index[-1].date()); e, t = evaluate(s, F, close, etf, "探索", list(RULES)); print("\n探索", e); print(t.T)
    o = t.loc["外さない"]; x = t.drop("外さない")
    go = list(x[(x["差"] < 0) & (x["大きな損"] < o["大きな損"]) & (x["2枠 年平均"] > o["2枠 年平均"])].sort_values("p").index[:3]); print("\n確認へ:", go or "なし")
    if not go: return
    if len(go) > 1: F["C"] = F[go].any(axis=1); print("C =", "・".join(go), "のどれか"); print(evaluate(s, F, close, etf, "探索", ["C"])[1].loc["C"]); go.append("C")
    e, t = evaluate(s, F, close, etf, "確認", go); print("\n確認", e); print(t.T); h = holm(t["p"].dropna().to_dict()); print("Holm", h); o = t.loc["外さない"]
    for n in go:
        r = t.loc[n]; v = [h[n] < .05, r["大きな損"] <= .9 * o["大きな損"], r["平均"] > o["平均"], r["2枠 年平均"] > max(o["2枠 年平均"], e["1321 年平均"]),
                           r["2枠 最大下落"] >= -.30 and r["2枠 最悪の年"] >= -.15, r["平均"] - .2 > 0, r["プラスの回"] >= .8]
        print(n, "2枠のやり方として仮の合格" if all(v) else "外す条件として仮の合格" if all(v[:3]) else "不合格", "".join(f" {i + 1}{'○' if z else '×'}" for i, z in enumerate(v)))


if __name__ == "__main__": main()
