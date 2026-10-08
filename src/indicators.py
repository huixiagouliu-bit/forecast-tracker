"""指標とシグナル。定義はバックテスト(Colabコード)と同一。"""
import numpy as np
import pandas as pd

from .config import MIN_TURNOVER_OKU


def prepare(raw):
    """yfinance(auto_adjust=False)の1銘柄分から、配当調整済みOHLCと指標を作る。足りなければNone。"""
    need = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    if raw is None or any(c not in raw.columns for c in need):
        return None
    df = raw.dropna(subset=need[:5]).copy()
    df = df[df["Volume"].notna()]
    if len(df) < 60:
        return None
    idx = df.index
    f = (df["Adj Close"] / df["Close"]).values            # 配当の調整係数(分割はCloseに織り込み済み)
    S = lambda a: pd.Series(np.asarray(a, dtype=float), index=idx)
    O, H, L = S(df["Open"].values * f), S(df["High"].values * f), S(df["Low"].values * f)
    C, V = S(df["Adj Close"].values), S(df["Volume"].values)
    pc = C.shift(1)
    tr = pd.concat([(H - L), (H - pc).abs(), (L - pc).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    ma20, sd20 = C.rolling(20).mean(), C.rolling(20).std()
    bbl = ma20 - 2 * sd20
    ibs = (C - L) / (H - L).replace(0, np.nan)
    vavg = V.rolling(20).mean()
    bb = ((L <= bbl * 1.02).astype(int).rolling(4).max() > 0) & (C > bbl)
    ib = (ibs <= 0.10) & (H > L)
    ev = (V > vavg.shift(1) * 3.0) & (C / pc - 1 >= 0.03)
    mask = (bb.fillna(False).astype(int) + 2 * ib.fillna(False).astype(int) + 4 * ev.fillna(False).astype(int))
    rc, rh, rl = S(df["Close"].values), S(df["High"].values), S(df["Low"].values)   # 実際の株価(円幅の表示用)
    rpc = rc.shift(1)
    rtr = pd.concat([(rh - rl), (rh - rpc).abs(), (rl - rpc).abs()], axis=1).max(axis=1)
    out = pd.DataFrame({
        "o": O, "h": H, "l": L, "c": C, "v": V, "atr": atr, "mask": mask,
        "turnover": (rc * V).rolling(20).mean() / 1e8,
        "atr_pct": atr / C * 100,
        "dist_ma200": (C / C.rolling(200).mean() - 1) * 100,
        "ret20": (C / C.shift(20) - 1) * 100,
        "raw_close": rc, "atr_raw": rtr.rolling(14).mean(),
    })
    return out


def is_signal_row(row):
    return bool(row["mask"] > 0 and np.isfinite(row["atr"]) and row["atr"] > 0
                and np.isfinite(row["turnover"]) and row["turnover"] >= MIN_TURNOVER_OKU)


def is_control_candidate(row):
    return bool(np.isfinite(row["atr"]) and row["atr"] > 0 and np.isfinite(row["turnover"])
                and row["turnover"] >= MIN_TURNOVER_OKU)
