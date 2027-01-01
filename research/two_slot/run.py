"""PICK-001 を動かす。 python research/two_slot/run.py データのフォルダ
確認と参考の期間は、探索で進めたものだけを計算する。"""
import sys
from pathlib import Path
import pandas as pd
from engine import ROOT, RANKS, DAYS, build, evaluate, advance, verdict, holm
from stable import NEW, build_new, evaluate_stable, advance_stable, verdict_stable

pd.set_option("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.4f}".format)
d = Path(sys.argv[1])
raw = {p.stem: pd.read_pickle(p) for p in sorted(d.glob("*.T.pkl"))}
raw_etf = raw.pop("1321.T")
u = pd.read_csv(ROOT / "data/universe.csv").set_index("ticker")["sector33"].to_dict()
s, close, etf = build(raw, u, raw_etf["Adj Close"])
new, full = build_new(raw, raw_etf, close)
print("銘柄", len(raw), "営業日", len(close), close.index[0].date(), close.index[-1].date())
old = list(RANKS) + DAYS
b, t = evaluate(s, close, etf, "探索", old); print("\n探索・選び方", b); print(t.T)
t2 = evaluate_stable(s, new, full, etf, "探索", old + NEW); print("\n探索・安定"); print(t2.T)
A, S = advance(t), advance_stable(t2); print("\n確認へ進むもの 選び方:", A or "なし", " 安定:", S or "なし")
ps, r = {}, {}
if A:
    r["A"] = evaluate(s, close, etf, "確認", A) + evaluate(s, close, etf, "参考", A)
    ps.update({"選び方" + k: v for k, v in r["A"][1]["p"].items()}); print("\n確認・選び方", r["A"][0]); print(r["A"][1].T); print("\n参考", r["A"][2]); print(r["A"][3].T)
if S:
    r["S"] = [evaluate_stable(s, new, full, etf, q, S) for q in ("確認", "参考")]
    ps.update({"安定" + k: v for k, v in r["S"][0]["p"].items()}); print("\n確認・安定"); print(r["S"][0].T); print("\n参考・安定"); print(r["S"][1].T)
h = holm(ps); print("\nHolm", h)
for v in ([verdict(r["A"][1], r["A"][0], r["A"][3], h)] if A else []) + ([verdict_stable(*r["S"], h)] if S else []):
    for k, x in v.items(): print(k, "合格" if all(x.values()) else "不合格", x)
