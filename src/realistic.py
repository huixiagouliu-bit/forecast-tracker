"""参考の成績: (1)2枠・5枠の再現に、含み損益とコストを入れた版 (2)取引終了前に記録された予想を除いた版。
記録・公式の成績・判断のルールには影響しない(読むだけ)。

  python -m src.realistic      今の記録で、この欄だけを表示する(価格は取得する。何も保存しない)
"""
import numpy as np
import pandas as pd

from . import config as C


def is_early(pred):
    """取引終了前に記録された予想(シグナル日と同じ日の、価格が確定する時刻より前)。"""
    t = pd.to_datetime(pred["recorded_at"], utc=True).dt.tz_convert("Asia/Tokyo")
    hh, mm = map(int, C.PRICE_FINAL_JST.split(":"))
    return (t.dt.strftime("%Y-%m-%d") == pred["signal_date"]) & (t.dt.hour * 60 + t.dt.minute < hh * 60 + mm)


def _open_trades(store, prepared):
    """公式のシグナルのうち、買った後でまだ決済されていないもの。買いは翌営業日の終値。"""
    p = store.open_predictions()
    p = p[(p["group"] == "signal") & (p["official"].astype(int) == 1)]
    rows = []
    for r in p.itertuples():
        df, sd = prepared.get(r.ticker), pd.Timestamp(r.signal_date)
        if df is None or sd not in df.index:
            continue
        e = df.index.get_loc(sd) + 1
        if e < len(df) and np.isfinite(df["c"].iloc[e]) and df["c"].iloc[e] > 0:
            rows.append({"id": r.id, "ticker": r.ticker, "entry_date": df.index[e]})
    return pd.DataFrame(rows, columns=["id", "ticker", "entry_date"])


def replay_mtm(m, opens, prepared, asof, slots, base, cost=C.COST_ROUNDTRIP_PCT, seeds=10):
    """report.replay_portfolio と同じ選び方・枠・資金配分で、毎日の終値で評価する。
    まだ持っている株も候補に入れ、コストは買いと売りで半分ずつ引く。"""
    s = m[m["group"] == "signal"].dropna(subset=["entry_date", "exit_date"])[["id", "ticker", "entry_date", "exit_date", "return_pct"]]
    if len(s) < 30:
        return None
    s = s.assign(entry_date=pd.to_datetime(s["entry_date"]), exit_date=pd.to_datetime(s["exit_date"]))
    asof, start, n_done = pd.Timestamp(asof), s["entry_date"].min(), len(s)
    if len(opens):
        s = pd.concat([s, opens.assign(exit_date=pd.NaT, return_pct=np.nan)], ignore_index=True)
    close = pd.DataFrame({t: prepared[t]["c"] for t in s["ticker"].unique() if t in prepared})
    days = pd.DatetimeIndex(sorted(set(close.index) | set(s["entry_date"]) | set(s["exit_date"].dropna())))
    days = days[(days >= start) & (days <= asof)]
    close = close.reindex(close.index.union(days)).ffill().reindex(days)

    def scaled(dd):
        return base if dd > -0.05 else base * 0.85 if dd > -0.10 else base * 0.70 if dd > -0.15 else base * 0.50

    by_day = {d: g.index.to_numpy() for d, g in s.groupby("entry_date")}
    tk, ex, ret = s["ticker"].tolist(), s["exit_date"].fillna(pd.Timestamp("2200-01-01")).tolist(), s["return_pct"].to_numpy(dtype=float)
    res = []
    for seed in range(seeds):
        rng = np.random.RandomState(seed)
        rnd = np.r_[rng.rand(n_done), rng.rand(len(s) - n_done)]       # 決済済みの分の乱数は、今の再現と同じ
        cap, peak, dd, pos, eq, no_px = 1.0, 1.0, 0.0, [], [], 0
        for d in days:
            for p in sorted([p for p in pos if ex[p[0]] <= d], key=lambda p: ex[p[0]]):
                cap += p[1] * (ret[p[0]] - cost) / 100; peak = max(peak, cap); dd = cap / peak - 1
            pos = [p for p in pos if not ex[p[0]] <= d]
            held = {tk[p[0]] for p in pos}
            for k in sorted(by_day.get(d, []), key=lambda k: rnd[k]):
                if len(pos) >= slots:
                    break
                if tk[k] in held:
                    continue
                px = close.at[d, tk[k]] if tk[k] in close.columns else np.nan
                no_px += not np.isfinite(px)
                pos.append((k, cap * scaled(dd), px)); held.add(tk[k])
            v = cap
            for k, size, px in pos:
                r = (close.at[d, tk[k]] / px - 1) * 100 if np.isfinite(px) else 0.0
                v += size * (r - cost / 2) / 100
            eq.append(v)
        c = np.array(eq)
        res.append((c[-1] - 1, float((c / np.maximum.accumulate(np.r_[1.0, c])[1:] - 1).min()), len(pos), no_px))
    finals = [r[0] for r in res]
    mid = res[int(np.argsort(finals)[len(finals) // 2])]
    return {"final": float(np.median(finals)), "mdd": mid[1], "lo": min(finals), "hi": max(finals),
            "n_open": mid[2], "no_px": max(r[3] for r in res)}


def realistic_section(store, prepared, asof, m, ports):
    """戻り値: (要点に足す行, 本文の行)。m は公式の決済済みの表、ports は今の再現の結果。"""
    from .report import _f, paired_stats, replay_portfolio
    cost = C.COST_ROUNDTRIP_PCT
    early_ids = set(store.pred.loc[is_early(store.pred), "id"])
    m2 = m[~m["id"].isin(early_ids)]
    opens = _open_trades(store, prepared)
    opens2 = opens[~opens["id"].isin(early_ids)]
    S = []
    L = ["## 参考: より実際に近い成績(判断には使わない)",
         f"コストの前提: 往復{cost}%(買いと売りで半分ずつ)。手数料と、思った値段で買えないずれの分を合わせた仮の値で、実測ではありません。", "",
         "### 2枠・5枠の再現に、含み損益とコストを入れる", "",
         "| 枠 | 計算 | 合計(10回の中央値) | 10回の最小〜最大 | 最大下落 |", "| --- | --- | --- | --- | --- |"]
    no_px = 0
    for slots, base in ((5, 0.20), (2, 0.50)):
        now = ports.get(slots)
        if now is None:
            L.append(f"| {slots}枠 | 決済済み30件未満のため未計算 | | | |"); continue
        pc = replay_portfolio(m.assign(return_pct=m["return_pct"] - cost), slots, base)
        a = replay_mtm(m, opens, prepared, asof, slots, base)
        b = replay_mtm(m2, opens2, prepared, asof, slots, base)
        for nm, p in (("今の再現(決済済みだけ・コスト0)", now), ("+コスト", pc)):
            L.append(f"| {slots}枠 | {nm} | {p['final']:+.1%} | {min(p['finals']):+.1%}〜{max(p['finals']):+.1%} | {p['mdd']:.1%}(決済分だけ) |")
        for nm, p in (("+コスト+含み損益", a), ("+コスト+含み損益、取引終了前の記録を除く", b)):
            if p is not None:
                no_px = max(no_px, p["no_px"])
                L.append(f"| {slots}枠 | {nm} | {p['final']:+.1%} | {p['lo']:+.1%}〜{p['hi']:+.1%} | {p['mdd']:.1%} |")
        S.append(f"- 参考・{slots}枠(含み損益・往復{cost}%のコスト込み): 合計 {a['final']:+.1%}、最大下落 {a['mdd']:.1%}"
                 + (f"、取引終了前の記録を除くと {b['final']:+.1%}" if b is not None else ""))
    L += ["", "含み損益は、毎日の終値で計算します。まだ売っていない株も買う候補に入れるので、選ばれる銘柄は今の再現と一部変わります。"
          "利確・損切は決めた値段で売れた前提のままです(始値が飛んだときのずれは、上の「ギャップ反映」を見る)。100株単位の制限も入れていません。"]
    if no_px:
        L.append(f"⚠ 株価が取れず、含み損益を0とした取引が最大{no_px}件あります。")
    # ---- 取引終了前の記録を除く ----
    e = store.pred[store.pred["id"].isin(early_ids)]
    L += ["", "### 取引終了前に記録された予想を除く(コスト前)", ""]
    if e.empty:
        L.append("取引終了前に記録された予想はありません。")
        return S, L
    L += [f"終値が決まる前に記録された予想が {len(e):,}件あります(シグナル {(e['group'] == 'signal').sum():,}件・対照群 {(e['group'] == 'control').sum():,}件。"
          f"シグナル日: {'、'.join(sorted(e['signal_date'].unique()))})。{C.PRICE_FINAL_JST}(日本時間)より前の記録を数えています。", "",
          "| | シグナル件数 | シグナル平均% | 勝率% | 対照群件数 | 対照群平均% | 日次ペア差%(95%信頼区間) |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for nm, x in (("今の公式", m), ("除いた場合", m2)):
        sg, ct, ps = x[x["group"] == "signal"]["return_pct"], x[x["group"] == "control"]["return_pct"], paired_stats(x)
        d = "n/a" if ps is None else f"{_f(ps['mean'])} [{_f(ps['mean'] - 1.96 * ps['se'])}, {_f(ps['mean'] + 1.96 * ps['se'])}]・{ps['n_days']}営業日"
        L.append(f"| {nm} | {len(sg):,} | {_f(float(sg.mean()))} | {(sg > 0).mean() * 100:.1f} | {len(ct):,} | {_f(float(ct.mean()))} | {d} |")
    o = store.out
    n_tm = int(((o["exit_reason"] == "TIME") & (o["exit_date"] == o["resolved_on"]) & o["exit_date"].isin(set(e["signal_date"]))).sum())
    if n_tm:
        L.append(f"\nこのほか、上の日に15営業日の期限で決済した {n_tm:,}件は、売値も終値が決まる前の値段です(表では除いていません)。")
    return S, L


def main():
    import datetime as dt
    from .indicators import prepare
    from .pipeline import trading_calendar
    from .providers import YahooProvider
    from .report import replay_portfolio, resolved_table
    from .store import Store
    store = Store(C.ROOT)
    tickers = sorted(store.pred["ticker"].unique())
    raw = YahooProvider().fetch(tickers, (dt.date.today() - dt.timedelta(days=C.LOOKBACK_DAYS)).isoformat())
    prepared = {t: p for t, df in raw.items() if (p := prepare(df)) is not None}
    m = resolved_table(store)
    asof = min(trading_calendar(prepared)[-1], pd.Timestamp(store.load_state()["last_processed_date"]))
    S, L = realistic_section(store, prepared, asof, m, {5: replay_portfolio(m, 5, 0.20), 2: replay_portfolio(m, 2, 0.50)})
    print("\n".join(S + [""] + L))


if __name__ == "__main__":
    main()
