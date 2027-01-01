"""参考の成績の確認(合成データ)。  python -m tests.test_realistic"""
import numpy as np
import pandas as pd

from src.realistic import is_early, replay_mtm
from src.report import replay_portfolio

# (1) 取引終了前の判定(記録はUTC)
p = pd.DataFrame({"signal_date": ["2026-12-16"] * 3 + ["2026-12-15"],
                  "recorded_at": ["2026-12-16T03:51:45Z", "2026-12-16T06:49:00Z", "2026-12-16T06:50:00Z", "2026-12-16T03:51:45Z"]})
assert is_early(p).tolist() == [True, True, False, False]

# (2) コスト0・持ち越しなしなら、合計は今の再現と同じ。コストだけなら、コストを引いた再現と同じ
r = np.random.default_rng(3)
days = pd.bdate_range("2026-01-05", periods=150)
prepared = {f"{i}.T": pd.DataFrame({"c": 1000 * np.exp(np.cumsum(r.normal(0, 0.03, 150)))}, index=days) for i in range(40)}
rows = []
for i in range(400):
    t, e, h = f"{r.integers(40)}.T", int(r.integers(0, 130)), int(r.integers(1, 16))
    c = prepared[t]["c"]
    rows.append({"id": str(i), "group": "signal", "ticker": t, "entry_date": str(days[e].date()), "exit_date": str(days[e + h].date()),
                 "return_pct": (c.iloc[e + h] / c.iloc[e] - 1) * 100})
m = pd.DataFrame(rows)
none = pd.DataFrame(columns=["id", "ticker", "entry_date"])
for slots, base in ((5, .2), (2, .5)):
    for cost in (0.0, 0.2):
        a = replay_portfolio(m.assign(return_pct=m["return_pct"] - cost), slots, base)
        b = replay_mtm(m, none, prepared, days[-1], slots, base, cost=cost)
        assert np.isclose(a["final"], b["final"]) and np.isclose(min(a["finals"]), b["lo"]), (slots, cost, a["final"], b)
        assert b["mdd"] <= a["mdd"] + 1e-12                     # 途中の含み損が入る分、下落は同じか大きい

# (3) 手計算: 1枠100%。30件は±0%で決済、最後に買った株が-10%のまま。途中で-20%まで下がる
d = pd.bdate_range("2026-01-05", periods=40)
flat = pd.DataFrame({"c": 100.0}, index=d)
down = flat.copy(); down.iloc[-3:, 0] = [80.0, 85.0, 90.0]
m = pd.DataFrame([{"id": str(i), "group": "signal", "ticker": "A", "entry_date": str(d[i].date()), "exit_date": str(d[i + 1].date()), "return_pct": 0.0} for i in range(30)])
op = pd.DataFrame([{"id": "x", "ticker": "B", "entry_date": d[35]}])
b = replay_mtm(m, op, {"A": flat, "B": down}, d[-1], 1, 1.0, cost=0.0)
assert np.isclose(b["final"], -0.10) and np.isclose(b["mdd"], -0.20) and b["n_open"] == 1
b = replay_mtm(m.assign(return_pct=0.1), op, {"A": flat, "B": down}, d[-1], 1, 1.0, cost=0.1)     # 買いの分(半分)だけ引く
assert np.isclose(b["final"], -0.1005)
print("すべて通りました")
