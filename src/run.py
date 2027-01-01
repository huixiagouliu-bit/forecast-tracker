"""毎回の起動: python -m src.run"""
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .backfill import backfill_open_fill
from .indicators import prepare
from .pipeline import Pipeline, trading_calendar
from .providers import YahooProvider, make_regime_fn
from .report import build_report
from .store import Store


def load_priors(root):
    p = Path(root) / "data" / "priors.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p)
    return {int(r.signal_mask): {"exp_ret": float(r.exp_ret), "p_win": float(r.p_win)} for r in df.itertuples()}


def main(root=None, provider=None, today=None):
    root = Path(root or C.ROOT)
    C.REPORT = root / "report"                       # テスト時に出力先を切り替える
    store = Store(root)
    universe = pd.read_csv(root / "data" / "universe.csv", dtype=str)
    uv = (root / "data" / "universe_version.txt").read_text(encoding="utf-8").strip()
    priors = load_priors(root)
    provider = provider or YahooProvider()
    today = pd.Timestamp(today or dt.date.today())
    start = (today - pd.Timedelta(days=C.LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    tickers = universe["ticker"].tolist()

    print(f"データ取得: {len(tickers)}銘柄 ({start}〜)")
    raw = provider.fetch(tickers, start)
    if len(raw) < 0.6 * len(tickers):
        print(f"取得できた銘柄が少なすぎます({len(raw)}/{len(tickers)})。記録せずに終了します。")
        return 1
    prepared = {t: p for t, df in raw.items() if (p := prepare(df)) is not None}
    n_ok, n_skip = backfill_open_fill(store, prepared)          # 既存の結果に、始値約定の列を後から埋める(元の列は変えない)
    if n_ok or n_skip:
        print(f"始値約定の補完: {n_ok}件 / 補完できず {n_skip}件")
    cal = trading_calendar(prepared)
    asof = cal[-1]
    warnings = []
    if (today - asof).days > 5:
        warnings.append(f"最新の営業日が {asof:%Y-%m-%d} です。データの更新が遅れている可能性があります。")
    n_asof = sum(1 for df in prepared.values() if asof in df.index)
    if n_asof < 0.9 * len(tickers):
        warnings.append(f"{asof:%m/%d} のデータがある銘柄は {n_asof}/{len(tickers)} です(取得漏れの可能性)。")

    state = store.load_state()
    last = pd.Timestamp(state["last_processed_date"]) if state.get("last_processed_date") else None
    if last is not None and last >= asof:
        print(f"新しい営業日がありません(最新 {asof:%Y-%m-%d} は処理済み)。")
        return 0
    dates = [d for d in cal if (last is None or d > last) and d <= asof] if last is not None else [asof]
    if len(dates) > 10:
        warnings.append(f"{len(dates) - 10} 営業日分は追いつけませんでした(直近10営業日のみ処理)。")
        dates = dates[-10:]
    if len(dates) > 1:
        warnings.append(f"{len(dates)} 営業日分をまとめて処理しました(遅れた分の予想は、2営業日以上遅れると公式の評価から除外されます)。")

    extras = provider.fetch_extras(start)
    regime_fn = make_regime_fn(extras.get("n225"), extras.get("usdjpy"))
    pl = Pipeline(store, uv, priors, prepared, cal, regime_fn)
    new_out, new_pred = [], []
    for d in dates:
        o, p = pl.process_date(d, asof)
        new_out += o; new_pred += p
        print(f"{d:%Y-%m-%d}: 決済 {len(o)} 件 / 新規シグナル {sum(1 for x in p if x['group'] == 'signal')} 件")

    prev = store.hist.iloc[-1] if len(store.hist) else None
    text, hist = build_report(store, universe, asof, dates, new_out, new_pred, extras, prev, warnings, prepared)
    store.add_history(hist)
    store.save_state({"last_processed_date": asof.strftime("%Y-%m-%d"), "universe_version": uv,
                      "updated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
    store.save()
    print("完了: report/latest.md を更新しました。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
