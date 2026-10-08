"""データ取得(yfinance)。"""
import time

import numpy as np
import pandas as pd


def _norm_index(df):
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df = df.copy()
    df.index = idx.normalize()
    return df[~df.index.duplicated(keep="last")].sort_index()


class YahooProvider:
    def __init__(self, batch=80, retries=3, pause=1.0):
        self.batch, self.retries, self.pause = batch, retries, pause

    def fetch(self, tickers, start):
        import yfinance as yf
        out = {}
        for b in range(0, len(tickers), self.batch):
            chunk = tickers[b:b + self.batch]
            data = None
            for k in range(self.retries):
                try:
                    data = yf.download(chunk, start=start, progress=False, group_by="ticker",
                                       threads=True, auto_adjust=False, actions=False)
                    if data is not None and not data.empty:
                        break
                except Exception as ex:                       # noqa: BLE001
                    print(f"  取得エラー(再試行{k + 1}/{self.retries}): {ex}")
                time.sleep(5 * (k + 1))
            if data is None or data.empty:
                continue
            if isinstance(data.columns, pd.MultiIndex):
                top = set(data.columns.get_level_values(0))
                for t in chunk:
                    if t in top:
                        out[t] = _norm_index(data[t])
            elif len(chunk) == 1:
                out[chunk[0]] = _norm_index(data)
            time.sleep(self.pause)
            print(f"  取得 {min(b + self.batch, len(tickers))}/{len(tickers)} (有効 {len(out)})", flush=True)
        return out

    def fetch_extras(self, start):
        import yfinance as yf
        res = {}
        for key, tk, col in (("n225", "^N225", "Close"), ("usdjpy", "JPY=X", "Close"), ("etf1321", "1321.T", "Adj Close")):
            try:
                d = yf.download(tk, start=start, progress=False, auto_adjust=False)
                if isinstance(d.columns, pd.MultiIndex):
                    d.columns = d.columns.get_level_values(0)
                res[key] = _norm_index(d)[col].dropna()
            except Exception as ex:                           # noqa: BLE001
                print(f"  補助データ取得エラー {tk}: {ex}")
                res[key] = pd.Series(dtype=float)
        return res


def make_regime_fn(n225, usdjpy):
    """月末(その日)時点で分かる局面タグ: 日経20日実現ボラ(年率%)、日経が200日線の上か、ドル円の6ヶ月変化。"""
    if n225 is None or len(n225) < 220:
        return lambda d: (np.nan, np.nan, np.nan)
    lr = np.log(n225).diff()
    vol = lr.rolling(20).std() * np.sqrt(252) * 100
    ma = n225.rolling(200).mean()

    def fn(d):
        try:
            v = float(vol.loc[:d].iloc[-1])
            a = float(n225.loc[:d].iloc[-1] > ma.loc[:d].iloc[-1])
            fx = np.nan
            if usdjpy is not None and len(usdjpy):
                cur = float(usdjpy.loc[:d].iloc[-1])
                past = usdjpy.loc[:d - pd.Timedelta(days=183)]
                if len(past):
                    fx = cur / float(past.iloc[-1]) - 1
            return round(v, 2), a, (round(fx, 4) if np.isfinite(fx) else np.nan)
        except Exception:                                      # noqa: BLE001
            return (np.nan, np.nan, np.nan)
    return fn
