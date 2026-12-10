"""結果表の「始値約定」の列を、既存の行に後から埋める(1回きりの補完。再計算が元の結果と合う行だけ)。
元の列(exit_px・return_pct・exit_date)は書き換えない。再計算の損益が元と0.05%以上ずれる行(データの訂正など)は、空のままにする。"""
import numpy as np
import pandas as pd

from .exits import find_exit


def backfill_open_fill(store, prepared):
    o = store.out
    need = o["return_open_pct"].isna() & o["return_pct"].notna() & o["exit_reason"].isin(["SL", "TP", "TIME"])
    n_ok = n_skip = 0
    for ix in o.index[need]:
        r = o.loc[ix]
        df = prepared.get(r["ticker"])
        sd = pd.Timestamp(r["signal_date"])
        if df is None or sd not in df.index:
            n_skip += 1; continue
        i = df.index.get_loc(sd)
        res = find_exit(df["o"].values, df["h"].values, df["l"].values, df["c"].values, df["atr"].values[i], i)
        if res["status"] != "done" or df.index[res["exit_i"]].strftime("%Y-%m-%d") != str(r["exit_date"]):
            n_skip += 1; continue
        if abs(round((res["exit_px"] / res["entry"] - 1) * 100, 4) - float(r["return_pct"])) > 0.05:
            n_skip += 1; continue
        o.at[ix, "exit_px_open"] = res["exit_px_open"]
        o.at[ix, "gap"] = res["gap"]
        o.at[ix, "return_open_pct"] = round((res["exit_px_open"] / res["entry"] - 1) * 100, 4)
        n_ok += 1
    return n_ok, n_skip
