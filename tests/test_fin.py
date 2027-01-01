"""合成データでの確認: (1)始値約定の判定がバックテストv3と一致 (2)毎日の処理を再生して新しい列が入る (3)補完が元の結果を変えない
(4)財務の結びつけは未来の開示を使わない (5)レポートの欄が出る。  python -m tests.test_fin"""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import config as C                                   # noqa: E402
from src import fundamentals as F                             # noqa: E402
from src.exits import find_exit                               # noqa: E402
from src.run import main                                      # noqa: E402
from src.store import Store                                   # noqa: E402

rng = np.random.default_rng(7)


def make(n, end, seed, base=1000.0, vol=0.025):
    r = np.random.default_rng(seed)
    idx = pd.bdate_range(end=end, periods=n)
    c = base * np.exp(np.cumsum(r.normal(0, vol, n)))
    o = c * (1 + r.normal(0, 0.012, n)); o[1:] = np.where(r.random(n - 1) < 0.15, c[:-1] * (1 + r.normal(0, 0.05, n - 1)), o[1:])
    h = np.maximum(o, c) * (1 + abs(r.normal(0, 0.012, n))); l = np.minimum(o, c) * (1 - abs(r.normal(0, 0.012, n)))
    v = r.integers(2_000_000, 4_000_000, n).astype(float)
    v[r.random(n) < 0.04] *= 4
    return pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c, "Adj Close": c, "Volume": v}, index=idx)


# ---- (1) find_exit: 水準約定は従来と同じ、始値約定はv3のE1と同じ ----
def exit_v3_e1(O, H, L, C, atr, i):
    e = i + 1
    if e >= len(C): return None
    pe = C[e]; tp, sl = pe + 4.0 * atr, pe - 1.5 * atr
    for k in range(e + 1, min(e + 15, len(C) - 1) + 1):
        if O[k] <= sl: return k, O[k]
        if O[k] >= tp: return k, O[k]
        if L[k] <= sl: return k, sl
        if H[k] >= tp: return k, tp
        if k == e + 15: return k, C[k]
    return None


bad = tot = gaps = 0
for s in range(40):
    d = make(300, "2026-12-01", s, vol=0.03)
    o, h, l, c = (d[x].values for x in ("Open", "High", "Low", "Close"))
    atr = pd.Series(np.maximum.reduce([h - l, abs(h - np.r_[c[0], c[:-1]]), abs(l - np.r_[c[0], c[:-1]])])).rolling(14).mean().values
    for i in range(20, 280, 7):
        a, b = find_exit(o, h, l, c, atr[i], i), exit_v3_e1(o, h, l, c, atr[i], i)
        if a["status"] != "done":
            bad += b is not None; continue
        tot += 1; gaps += a["gap"]
        if b is None or b[0] != a["exit_i"] or abs(b[1] - a["exit_px_open"]) > 1e-9:
            bad += 1
        if a["reason"] in ("SL", "TP") and a["gap"] == 0:
            assert abs(a["exit_px_open"] - a["exit_px"]) < 1e-9          # ギャップなしなら水準と同じ
print(f"(1) 始値約定の一致: 不一致 {bad} / {tot}件(ギャップ決済 {gaps}件)"); assert bad == 0 and gaps > 0


# ---- (2) 毎日の再生 ----
class Prov:
    def __init__(self, data, upto): self.data, self.upto = data, upto
    def fetch(self, tickers, start): return {t: d.loc[:self.upto] for t, d in self.data.items() if t in tickers}
    def fetch_extras(self, start):
        i = pd.bdate_range(end=self.upto, periods=300)
        s = pd.Series(30000 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, 300))), index=i)
        return {"n225": s, "usdjpy": s / 200, "etf1321": s / 10}


end = pd.Timestamp("2026-12-09")
tickers = [f"{2000 + i}.T" for i in range(80)]
data = {t: make(330, end, i, vol=0.03) for i, t in enumerate(tickers)}
tmp = Path(tempfile.mkdtemp())
(tmp / "data").mkdir(); (tmp / "report").mkdir()
pd.DataFrame({"ticker": tickers, "code": [t[:4] for t in tickers], "name": tickers, "sector33": "x", "size_class": "x"}).to_csv(tmp / "data" / "universe.csv", index=False)
(tmp / "data" / "universe_version.txt").write_text("test")
days = list(pd.bdate_range(end=end, periods=60))
for d in days[:-30][::1]:                                   # 前半は旧い形式(列なし)を想定せず、ふつうに回す
    main(root=tmp, provider=Prov(data, d), today=d)
st = Store(tmp)
print("(2) 結果", len(st.out), "件 / 始値約定の列 非空", int(st.out["return_open_pct"].notna().sum()), "/ ギャップ", int(pd.to_numeric(st.out["gap"], errors="coerce").sum()))
assert st.out["return_open_pct"].notna().sum() == st.out[st.out.exit_reason.isin(["SL", "TP", "TIME"])].shape[0] > 50

# ---- (3) 旧い形式(新しい列なし)にして、補完する。元の列は変わらない ----
o = pd.read_csv(tmp / "data" / "outcomes.csv", dtype=str)
before = o.drop(columns=["exit_px_open", "return_open_pct", "gap"])
before.to_csv(tmp / "data" / "outcomes.csv", index=False)
(tmp / "data" / "state.json").write_text('{"last_processed_date": "%s"}' % days[-31].strftime("%Y-%m-%d"))
main(root=tmp, provider=Prov(data, days[-30]), today=days[-30])
after = pd.read_csv(tmp / "data" / "outcomes.csv", dtype=str)
a_ = after[before.columns].iloc[: len(before)].reset_index(drop=True)
b_ = before.reset_index(drop=True)
same = True
for c_ in before.columns:                                  # 文字列の書き方(1000と1000.0)の違いは無視して、値で比べる
    x, y = pd.to_numeric(a_[c_], errors="coerce"), pd.to_numeric(b_[c_], errors="coerce")
    same &= bool(((x - y).abs().fillna(0) < 1e-6).all() and (a_[c_].isna() == b_[c_].isna()).all()) if y.notna().any() else bool((a_[c_].fillna("") == b_[c_].fillna("")).all())
filled = after.iloc[: len(before)]["return_open_pct"].notna().mean()
print(f"(3) 元の列は変わらない: {same} / 補完できた割合 {filled * 100:.1f}%")
assert same and filled > 0.97
for d in days[-29:]:
    main(root=tmp, provider=Prov(data, d), today=d)
st = Store(tmp); print("    最終: 予想", len(st.pred), "件 / 結果", len(st.out), "件")

# ---- (4) 財務の結びつけ ----
fins = {}
def fake_fetch(code):
    t = code[:-1] + ".T"
    k = int(code[:4])
    # 3回の開示。k%2==0 は黒字・高い自己資本比率で始まり、あとから赤字になる(未来の開示を使えば結果が変わる)
    if k % 2 == 0:
        rows = [("2026-05-10", 100, 0.40), ("2026-08-10", 50, 0.35), ("2026-11-10", -80, 0.35)]
    else:
        rows = [("2026-05-10", -30, 0.50), ("2026-08-10", -20, 0.10), ("2026-11-10", 40, 0.10)]
    return [{"DiscDate": d, "OP": op, "EqAR": eq, "DiscNo": i} for i, (d, op, eq) in enumerate(rows)]
F.SLEEP = 0
today = pd.Timestamp("2027-03-20")                          # シグナルが90日たったあと
n, calls, failed = F.run(tmp, fetcher=fake_fetch, today=today)
fl = pd.read_csv(tmp / "data" / "fin_flags.csv", dtype={"signal_date": str})
print(f"(4) 結びつけ {n}件 / API {calls}回 / 失敗 {failed}")
for r in fl.dropna(subset=["disc_date"]).head(400).itertuples():
    assert r.disc_date <= r.signal_date, "未来の開示を使った"
    k = int(r.ticker[:4])
    exp = (r.signal_date >= "2026-08-10" and k % 2 == 0 and r.signal_date < "2026-11-10") or (r.signal_date >= "2026-05-10" and r.signal_date < "2026-08-10" and k % 2 == 0)
    if r.signal_date >= "2026-11-10":
        exp = False                                          # どちらも通らない(偶数=赤字、奇数=自己資本比率10%)
    if r.signal_date < "2026-08-10" and k % 2 == 1:
        exp = False                                          # 営業利益がマイナス
    assert int(r.flag) == int(exp), (r.signal_date, k, r.flag, exp)
f2 = F.run(tmp, fetcher=fake_fetch, today=today)
assert f2[0] == 0, "同じ日の二重実行で増えた"
print("    未来の開示は使わない・二重実行で増えない: OK")
o = F.run(tmp, fetcher=None, key=None, today=today)          # キーなし=何もしない
assert o == (0, 0, 0)

# ---- (5) レポートの欄 ----
st = Store(tmp)
for line in F.fin_section(st):
    print("   ", line)
txt = (tmp / "report" / "latest.md").read_text(encoding="utf-8")
assert "ギャップ反映(始値約定)" in txt and "財務フィルターの影の記録" in txt
assert "+コスト+含み損益" in txt and "処理中にエラー" not in txt
print("(5) レポートに欄が出る: OK")
shutil.rmtree(tmp)
print("すべて通りました")
