"""決済判定。バックテストと同一: 翌日引けエントリー、同じ日は損切優先、最大15営業日。
exit_px は従来どおり水準(利確・損切の価格)での約定。exit_px_open / gap は、始値が水準を飛び越えたら始値で約定する版(E1)。
"""
import numpy as np

from .config import TP_M, SL_M, HOLD


def find_exit(o, h, l, c, atr_sig, i):
    """シグナル日のインデックスi。戻り値: dict(status=open/done/invalid, ...)"""
    n = len(c)
    e = i + 1
    if e >= n:
        return {"status": "open"}
    entry = c[e]
    if not np.isfinite(entry) or entry <= 0 or not np.isfinite(atr_sig) or atr_sig <= 0:
        return {"status": "invalid"}
    first, last = i + 2, e + HOLD
    tp, sl = entry + atr_sig * TP_M, entry - atr_sig * SL_M
    for k in range(first, min(last, n - 1) + 1):
        if l[k] <= sl or h[k] >= tp:
            # 始値が水準を飛び越えていたら(ギャップ)、始値で約定する(E1。バックテストv3と同じ判定順)
            if o[k] <= sl:
                px_open, gap = o[k], 1
            elif o[k] >= tp:
                px_open, gap = o[k], 1
            else:
                px_open, gap = (sl if l[k] <= sl else tp), 0
            if l[k] <= sl:
                return {"status": "done", "entry_i": e, "entry": entry, "exit_i": k, "exit_px": sl, "reason": "SL",
                        "exit_px_open": px_open, "gap": gap}
            return {"status": "done", "entry_i": e, "entry": entry, "exit_i": k, "exit_px": tp, "reason": "TP",
                    "exit_px_open": px_open, "gap": gap}
    if last <= n - 1:
        return {"status": "done", "entry_i": e, "entry": entry, "exit_i": last, "exit_px": c[last], "reason": "TIME",
                "exit_px_open": c[last], "gap": 0}
    return {"status": "open", "entry_i": e, "entry": entry}
