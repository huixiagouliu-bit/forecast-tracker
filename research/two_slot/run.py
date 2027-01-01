"""PICK-001 を動かす。 python research/two_slot/run.py データのフォルダ
確認と参考の期間は、探索で進めたものだけを計算する。"""
import sys
from pathlib import Path
import pandas as pd
from engine import ROOT, RANKS, DAYS, build, evaluate, advance, verdict

pd.set_option("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.4f}".format)
d = Path(sys.argv[1])
raw = {p.stem: pd.read_pickle(p) for p in sorted(d.glob("*.T.pkl"))}
etf = raw.pop("1321.T")["Adj Close"]
u = pd.read_csv(ROOT / "data/universe.csv").set_index("ticker")["sector33"].to_dict()
s, close, etf = build(raw, u, etf)
print("銘柄", len(raw), "営業日", len(close), close.index[0].date(), close.index[-1].date())
names = list(RANKS) + DAYS
b, t = evaluate(s, close, etf, "探索", names); print("\n探索", b); print(t.T)
go = advance(t); print("\n確認へ進むもの:", go or "なし")
if go:
    cb, ct = evaluate(s, close, etf, "確認", go); print("\n確認", cb); print(ct.T)
    rb, rt = evaluate(s, close, etf, "参考", go); print("\n参考", rb); print(rt.T)
    for k, v in verdict(ct, cb, rt).items():
        print(k, "合格" if all(v.values()) else "不合格", v)
