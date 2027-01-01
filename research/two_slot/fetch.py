"""PICK-001 の株価を Yahoo から取る(2016-12-26〜2026-09-18)。 python research/two_slot/fetch.py 保存先
保存先はリポジトリの外にする(株価はコミットしない)。途中で止まったら、同じコマンドで続きから。"""
import sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
import requests
ROOT = Path(__file__).resolve().parents[2]
URL = "https://query1.finance.yahoo.com/v8/finance/chart/"
A, B = pd.Timestamp("2016-12-26"), pd.Timestamp("2026-09-18")
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)


def get(t, a, b, interval):
    q = {"period1": int(a.timestamp()), "period2": int(b.timestamp()), "interval": interval, "events": "div,split"}
    for k in range(4):
        r = requests.get(URL + t, params=q, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        if r.status_code == 200:
            return r.json()["chart"]["result"][0]
        if r.status_code == 404:
            return None
        time.sleep(5 * 2 ** k)
    raise RuntimeError(f"{t}: HTTP {r.status_code}")


def one(t):
    f = out / f"{t}.pkl"
    if f.exists():
        return None
    try:
        j = get(t, A, B + pd.Timedelta(days=1), "1d")
        if not j or not j.get("timestamp"):
            return f"{t}: データなし"
        late = get(t, B + pd.Timedelta(days=1), pd.Timestamp.now(), "1mo") or {}      # 分割の記録だけ使う
        q = j["indicators"]["quote"][0]
        ix = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("Asia/Tokyo").tz_localize(None).normalize()
        d = pd.DataFrame({k.title(): q[k] for k in ("open", "high", "low", "close", "volume")}, index=ix)
        d["Adj Close"] = j["indicators"]["adjclose"][0]["adjclose"]
        d = d[~d.index.duplicated(keep="last")].sort_index().loc[A:B]
        d["Unadj"] = d["Close"]
        for s in [*j.get("events", {}).get("splits", {}).values(), *late.get("events", {}).get("splits", {}).values()]:
            day = pd.Timestamp(s["date"], unit="s", tz="UTC").tz_convert("Asia/Tokyo").tz_localize(None).normalize()
            d.loc[d.index < day, "Unadj"] *= s["numerator"] / s["denominator"]
        d.to_pickle(f)
        time.sleep(0.3)
    except Exception as ex:  # noqa: BLE001
        return f"{t}: {ex}"


ts = ["1321.T", *pd.read_csv(ROOT / "data/universe.csv")["ticker"]]
with ThreadPoolExecutor(3) as ex:
    err = [e for e in ex.map(one, ts) if e]
print("取得", len(list(out.glob("*.pkl"))), "/", len(ts)); print("\n".join(err[:30]))
