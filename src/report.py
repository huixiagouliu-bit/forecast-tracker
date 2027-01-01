"""レポート(Markdown+グラフ)の生成。"""
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def resolved_table(store, official_only=True):
    m = store.pred.merge(store.out[["id", "exit_reason", "return_pct", "entry_date", "exit_date", "hold_days", "resolved_on",
                                    "return_open_pct", "gap"]], on="id")
    m = m[m["return_pct"].notna()].copy()
    m["return_pct"] = m["return_pct"].astype(float)
    m["return_open_pct"] = pd.to_numeric(m["return_open_pct"], errors="coerce")
    m["gap"] = pd.to_numeric(m["gap"], errors="coerce")
    if official_only:
        m = m[m["official"].astype(int) == 1]
    return m


def paired_stats(m):
    if m.empty:
        return None
    g = m.groupby(["signal_date", "group"])["return_pct"].mean().unstack("group")
    if "signal" not in g.columns or "control" not in g.columns:
        return None
    g = g.dropna(subset=["signal", "control"])
    if len(g) == 0:
        return None
    d = g["signal"] - g["control"]
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return {"n_days": n, "mean": float(d.mean()), "se": float(se) if np.isfinite(se) else np.nan, "series": d}


def _f(x, nd=3, sign=True):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def replay_portfolio(m, slots, base, seeds=10, init=1_000_000):
    """記録したシグナルから、5枠(または2枠)の資産曲線を再現する。同じ日の選び方はランダム。"""
    s = m[m["group"] == "signal"].dropna(subset=["entry_date", "exit_date"]).copy()
    if len(s) < 30:
        return None
    s["entry_date"] = pd.to_datetime(s["entry_date"]); s["exit_date"] = pd.to_datetime(s["exit_date"])

    def scaled(dd):
        return base if dd > -0.05 else base * 0.85 if dd > -0.10 else base * 0.70 if dd > -0.15 else base * 0.50

    finals, curves = [], []
    for seed in range(seeds):
        rng = np.random.RandomState(seed)
        order = s.assign(_r=rng.rand(len(s))).sort_values(["entry_date", "_r"])
        cap, peak, dd, open_pos, curve = init, init, 0.0, [], []
        for ed, grp in order.groupby("entry_date", sort=True):
            for p in sorted([p for p in open_pos if p[0] <= ed], key=lambda p: p[0]):
                cap += p[1] * p[2] / 100; peak = max(peak, cap); dd = cap / peak - 1; curve.append((p[0], cap))
            open_pos = [p for p in open_pos if p[0] > ed]
            held = {p[3] for p in open_pos}
            for r in grp.itertuples():
                if len(open_pos) >= slots:
                    break
                if r.ticker in held:
                    continue
                open_pos.append((r.exit_date, cap * scaled(dd), r.return_pct, r.ticker)); held.add(r.ticker)
        for p in sorted(open_pos, key=lambda p: p[0]):
            cap += p[1] * p[2] / 100; peak = max(peak, cap); dd = cap / peak - 1; curve.append((p[0], cap))
        c = pd.DataFrame(curve, columns=["date", "cap"]).drop_duplicates("date", keep="last").set_index("date")["cap"]
        finals.append(c.iloc[-1] / init - 1)
        curves.append(c)
    k = int(np.argsort(finals)[len(finals) // 2])
    c = curves[k]
    return {"final": float(np.median(finals)), "mdd": float(((c / c.cummax() - 1).min())), "curve": c,
            "start": s["entry_date"].min(), "end": s["exit_date"].max(), "n": len(s), "finals": finals}


def make_charts(outdir, pstat, port, etf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    made = []
    if pstat is not None and pstat["n_days"] >= 5:
        d = pstat["series"].sort_index()
        rm = d.expanding().mean()
        se = d.expanding().std(ddof=1) / np.sqrt(np.arange(1, len(d) + 1))
        fig, ax = plt.subplots(figsize=(7, 3.4))
        ax.plot(pd.to_datetime(d.index), rm.values, label="mean (signal - control, % per trade)")
        ax.fill_between(pd.to_datetime(d.index), (rm - 1.96 * se).values, (rm + 1.96 * se).values, alpha=0.2, label="95% CI")
        ax.axhline(0, color="k", lw=0.8); ax.set_title("Signal minus control (daily paired, cumulative mean)")
        ax.legend(fontsize=8); fig.autofmt_xdate(); fig.tight_layout()
        fig.savefig(outdir / "paired_diff.png", dpi=110); plt.close(fig); made.append("paired_diff.png")
    if port is not None:
        c = port["curve"]; fig, ax = plt.subplots(figsize=(7, 3.4))
        ax.plot(c.index, c.values / c.iloc[0], label="replay of recorded signals")
        if etf is not None and len(etf):
            e = etf.loc[port["start"]:port["end"]]
            if len(e) > 2:
                ax.plot(e.index, e.values / e.iloc[0], label="Nikkei 225 ETF (1321)")
        ax.set_title("Portfolio replay vs ETF (normalized)"); ax.legend(fontsize=8); fig.autofmt_xdate(); fig.tight_layout()
        fig.savefig(outdir / "portfolio.png", dpi=110); plt.close(fig); made.append("portfolio.png")
    return made


def build_report(store, universe, asof, run_dates, new_out, new_pred, extras, prev_hist, warnings, prepared=None):
    names = dict(zip(universe["ticker"], universe["name"]))
    m = resolved_table(store)
    allres = resolved_table(store, official_only=False)
    ps = paired_stats(m)
    sig, ctl = m[m.group == "signal"], m[m.group == "control"]
    npred_sig = int((store.pred.group == "signal").sum())
    first = store.pred["signal_date"].min() if len(store.pred) else None
    ports = {slots: replay_portfolio(m, slots, base) for slots, base in ((5, 0.20), (2, 0.50))}
    months = ((asof - pd.Timestamp(first)).days / 30.4) if first else 0
    etf_s = extras.get("etf1321")
    today_sig = store.pred[(store.pred.group == "signal") & (store.pred.signal_date == asof.strftime("%Y-%m-%d"))]
    budget = C.CAPITAL_YEN / C.SLOTS
    n_afford = int(sum(1 for r in today_sig.itertuples() if r.close_raw > 0 and budget // (r.close_raw * 100) >= 1))
    # ---- 要点(短い版。これだけを貼れば、状況が分かる) ----
    S = ["## 要点(30秒で読む)"]
    S.append(f"- 記録 {npred_sig:,}件(シグナル)。決済済み(公式): シグナル {len(sig):,}件・対照群 {len(ctl):,}件。経過 {months:.1f}ヶ月(判断は {C.DECISION_N:,}件か{C.DECISION_MONTHS}ヶ月)")
    if ps is not None:
        lo_, hi_ = ps["mean"] - 1.96 * ps["se"], ps["mean"] + 1.96 * ps["se"]
        S.append(f"- シグナル−対照群(日次ペア差): {_f(ps['mean'])}%、95%信頼区間 [{_f(lo_)}, {_f(hi_)}]、{ps['n_days']}営業日" + ("(日数が少なく参考値)" if ps["n_days"] < 30 else ""))
    else:
        S.append("- シグナル−対照群: まだ算出できません(同じ日の両方が決済されるまで)")
    if len(sig):
        S.append(f"- 平均リターン(コスト前): シグナル {_f(float(sig['return_pct'].mean()))}%(勝率 {(sig['return_pct'] > 0).mean() * 100:.0f}%)" + (f" / 対照群 {_f(float(ctl['return_pct'].mean()))}%" if len(ctl) else ""))
    for slots in (5, 2):
        pp = ports[slots]
        if pp is not None:
            ev_ = ""
            if etf_s is not None and len(etf_s):
                e_ = etf_s.loc[pp["start"]:pp["end"]]
                if len(e_) > 2:
                    ev_ = f"、日経225ETF(同期間) {e_.iloc[-1] / e_.iloc[0] - 1:+.1%}"
            S.append(f"- {slots}枠の再現: 合計 {pp['final']:+.1%}、実現MaxDD {pp['mdd']:.1%}{ev_}(含み損・コストは含まない)")
    real_L = []
    if prepared is not None:
        try:                                       # 参考の成績(含み損益・コスト込み、取引終了前の記録を除いた版)
            from .realistic import realistic_section
            real_S, real_L = realistic_section(store, prepared, asof, m, ports)
            S += real_S
        except Exception as ex:                    # noqa: BLE001  欄の失敗で本体のレポートを止めない
            real_L = [f"## 参考: より実際に近い成績\n- 処理中にエラー: {ex}"]
    S.append(f"- 今日のシグナル {len(today_sig)}件(1枠{budget:,.0f}円で買える {n_afford}件)")
    S.append("- 判断: " + ("判断時期の前。結論は出さず、記録だけ見る" if not (len(sig) >= C.DECISION_N or months >= C.DECISION_MONTHS) else "判断時期。下の「判断の準備状況」を見る"))
    L = []
    L.append(f"# 予想記録・採点レポート  {asof:%Y-%m-%d}\n")
    L.append(f"- 処理した営業日: {', '.join(d.strftime('%m/%d') for d in run_dates)}  / 記録開始: {first}")
    L.append(f"- シグナルの予想 {npred_sig:,} 件(決済済み・公式 {len(sig):,} 件) / 対照群 決済済み {len(ctl):,} 件")
    for w in warnings:
        L.append(f"- ⚠ {w}")
    L.append("")
    L += S
    L.append("")
    # --- 前回との差 ---
    L.append("## 今回の更新と、前回との差")
    if prev_hist is not None:
        dn = len(sig) - int(prev_hist["n_res_signal"])
        L.append(f"- 新たに決済されたシグナル(公式): {dn:+d} 件(前回までの累計 {int(prev_hist['n_res_signal']):,})")
        if ps is not None and np.isfinite(prev_hist["paired_mean"]):
            L.append(f"- シグナル−対照群(日次ペア差)の平均: {_f(ps['mean'])}% (前回 {_f(float(prev_hist['paired_mean']))}% → 変化 {_f(ps['mean'] - float(prev_hist['paired_mean']))}pt)")
    else:
        L.append("- 初回の記録です(前回の比較なし)。")
    # --- 前回の予想と結果の乖離(今回決済された分) ---
    nr = pd.DataFrame(new_out)
    if len(nr):
        nr = nr[nr["return_pct"].notna() & (nr["group"] == "signal")]
    if len(nr):
        pr = store.pred.set_index("id")
        nr = nr.assign(exp=nr["id"].map(pr["exp_ret"]), types=nr["id"].map(pr["signal_types"]))
        L.append(f"- 今回決済されたシグナル {len(nr)} 件: 予想の期待値(平均) {_f(float(nr['exp'].astype(float).mean()))}% / 実際の平均 {_f(float(nr['return_pct'].astype(float).mean()))}%")
        L.append("\n| 銘柄 | シグナル日 | 種類 | 予想(期待値%) | 実際(%) | 決済理由 | 保有日数 |\n| --- | --- | --- | --- | --- | --- | --- |")
        for r in nr.sort_values("return_pct").head(15).itertuples():
            L.append(f"| {r.ticker} {names.get(r.ticker, '')} | {r.signal_date} | {r.types} | {_f(float(r.exp))} | {_f(float(r.return_pct))} | {r.exit_reason} | {r.hold_days} |")
        if len(nr) > 15:
            L.append(f"\n(損益の悪い順に15件のみ表示。全{len(nr)}件)")
    L.append("")
    # --- 明日の候補 ---
    L.append("## 明日の引けで買う候補(大引不成)")
    cand = store.pred[(store.pred.group == "signal") & (store.pred.signal_date == asof.strftime("%Y-%m-%d"))]
    if len(cand) == 0:
        L.append("今日の条件を満たすシグナルはありません。")
    else:
        L.append(f"資金 {C.CAPITAL_YEN:,.0f}円・{C.SLOTS}枠 → 1枠 {budget:,.0f}円。利確=エントリー価格+ATR×{C.TP_M}、損切=エントリー価格−ATR×{C.SL_M}、15営業日で手仕舞い。")
        L.append("同じ日に枠より多く出たら、選び方は自由(特徴量での優先順位づけは効果が確認できなかった)。見送りルール(個別の悪材料・保有中の銘柄)は、手動で確認する。\n")
        rows_ = []
        for r in cand.sort_values("turnover_oku", ascending=False).itertuples():
            lots = int(budget // (r.close_raw * 100)) if r.close_raw > 0 else 0
            if lots >= 1:
                rows_.append((r, lots))
        MAX_ROWS = 30
        L.append("| 銘柄 | 種類 | 終値(円) | ATR(円) | 利確幅 | 損切幅 | 1枠で買える株数 | 予想 期待値%/勝率 | A/B |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for r, lots in rows_[:MAX_ROWS]:
            ab = ("A" if int(r.ruleA) else "-") + ("B" if int(r.ruleB) else "-")
            L.append(f"| {r.ticker} {names.get(r.ticker, '')} | {r.signal_types} | {r.close_raw:,.0f} | {r.atr_raw:,.1f} | +{C.TP_M * r.atr_raw:,.0f}円 | -{C.SL_M * r.atr_raw:,.0f}円 | {lots * 100}株 | {_f(float(r.exp_ret), 2)}/{_f(float(r.p_win) * 100, 0, False)}% | {ab} |")
        hidden = len(rows_) - min(len(rows_), MAX_ROWS)
        L.append(f"\nシグナルは合計 {len(cand)} 件。1枠{budget:,.0f}円で買えるのは {len(rows_)} 件で、売買代金の多い順に最大{MAX_ROWS}件を表示" + (f"(残り{hidden}件は省略)" if hidden else "") + "。A/Bは事前登録のシャドウルール(判断には使わない)。")
        L.append("買えない銘柄も、シグナルの記録と採点にはすべて入っています(採点に資金上限は使っていません)。全件は data/predictions.csv にあります。")
    L.append("")
    # --- 累積成績 ---
    L.append("## 累積成績(公式・コスト前)")
    if len(sig) == 0:
        L.append("決済済みのシグナルがまだありません(最初の決済は、記録から最短で2営業日後、最長で約16営業日後)。")
    else:
        L.append("| | 件数 | 平均リターン(%) | 勝率(%) |\n| --- | --- | --- | --- |")
        for nm, x in (("シグナル", sig), ("対照群", ctl)):
            if len(x):
                L.append(f"| {nm} | {len(x):,} | {_f(float(x['return_pct'].mean()))} | {(x['return_pct'] > 0).mean() * 100:.1f} |")
        if ps is not None:
            lo, hi = ps["mean"] - 1.96 * ps["se"], ps["mean"] + 1.96 * ps["se"]
            L.append(f"\n**シグナル−対照群(日次ペア差)**: 平均 {_f(ps['mean'])}%、95%信頼区間 [{_f(lo)}, {_f(hi)}]、{ps['n_days']}営業日"
                     f"{'(日数が少ないので参考値)' if ps['n_days'] < 30 else ''}")
        else:
            L.append("\n対照群との比較は、同じ日の両方が決済されるまで出せません。")
        so = sig.dropna(subset=["return_open_pct"])
        if len(so):
            L.append(f"\n**ギャップ反映(始値約定)**: シグナル {len(so):,}件で、水準約定 {_f(float(so['return_pct'].mean()))}% → 始値約定 {_f(float(so['return_open_pct'].mean()))}%(ギャップ決済 {so['gap'].mean() * 100:.1f}%)。実運用の目安は始値約定側。")
        L.append("\n### シグナル種類別(予想との比較)\n\n| 種類 | 件数 | 実際の平均% | 予想の期待値% | 実際の勝率% | 予想の勝率% |\n| --- | --- | --- | --- | --- | --- |")
        for k, x in sig.groupby("signal_types"):
            L.append(f"| {k} | {len(x)} | {_f(float(x['return_pct'].mean()))} | {_f(float(x['exp_ret'].astype(float).mean()), 3)} | {(x['return_pct'] > 0).mean() * 100:.1f} | {float(x['p_win'].astype(float).mean()) * 100:.1f} |")
        L.append("\n### 決済理由の割合(%)\n\n| | 利確(TP) | 損切(SL) | 期限(TIME) |\n| --- | --- | --- | --- |")
        for nm, x in (("シグナル", sig), ("対照群", ctl)):
            if len(x):
                s = x["exit_reason"].value_counts(normalize=True) * 100
                L.append(f"| {nm} | {s.get('TP', 0):.1f} | {s.get('SL', 0):.1f} | {s.get('TIME', 0):.1f} |")
        # 局面別
        v = sig.assign(vb=pd.cut(sig["vol20"].astype(float), [-1, C.VOL_LOW, C.VOL_HIGH, 999], labels=["低ボラ", "中ボラ", "高ボラ"]))
        if v["vb"].notna().any():
            L.append("\n### 日経のボラ別(判断には使わない・記録のみ)\n\n| 局面 | 件数 | 平均リターン% |\n| --- | --- | --- |")
            for k, x in v.groupby("vb", observed=True):
                L.append(f"| {k} | {len(x)} | {_f(float(x['return_pct'].mean()))} |")
        sh = sig.assign(A=sig["ruleA"].astype(int) == 1, B=sig["ruleB"].astype(int) == 1)
        L.append("\n### シャドウルール(事前登録・判断には使わない)\n\n| ルール | 該当 | 平均% | それ以外 | 平均% |\n| --- | --- | --- | --- | --- |")
        for nm, col in (("A ボラ高&流動性高", "A"), ("B 上昇トレンド中の押し目", "B")):
            a, b = sh[sh[col]], sh[~sh[col]]
            L.append(f"| {nm} | {len(a)} | {_f(float(a['return_pct'].mean())) if len(a) else 'n/a'} | {len(b)} | {_f(float(b['return_pct'].mean())) if len(b) else 'n/a'} |")
    L.append("")
    # --- ポートフォリオ再現 ---
    L.append("## ポートフォリオ再現(記録したシグナルから、同じ日の選び方をランダムにして10回の中央値)")
    for slots, base in ((5, 0.20), (2, 0.50)):
        p = ports[slots]
        if p is None:
            L.append(f"- {slots}枠: 決済済み30件未満のため未計算")
        else:
            etf = extras.get("etf1321")
            ev = ""
            if etf is not None and len(etf):
                e = etf.loc[p["start"]:p["end"]]
                if len(e) > 2:
                    ev = f" / 日経225ETF(同期間) {e.iloc[-1] / e.iloc[0] - 1:+.1%}"
            L.append(f"- {slots}枠×{int(base * 100)}%: 期間 {p['start']:%Y-%m-%d}〜{p['end']:%Y-%m-%d}、合計 {p['final']:+.1%}、実現MaxDD {p['mdd']:.1%}{ev}(コスト0・約{p['n']}件)")
    if real_L:
        L += [""] + real_L
    try:                                           # 財務フィルターの影の記録(台帳 #26)
        from .fundamentals import fin_section
        L.append("")
        L += fin_section(store, asof)
        L.append("")
    except Exception as ex:                        # noqa: BLE001  欄の失敗で本体のレポートを止めない
        L.append(f"\n## 財務フィルターの影の記録\n- 処理中にエラー: {ex}\n")
    made = make_charts(C.REPORT / "charts", ps, ports.get(5), extras.get("etf1321"))
    for f in made:
        L.append(f"\n![{f}](charts/{f})")
    L.append("")
    # --- 判断の準備状況 ---
    L.append("## 判断の準備状況(事前登録ルール)")
    months = ((asof - pd.Timestamp(first)).days / 30.4) if first else 0
    ready = len(sig) >= C.DECISION_N or months >= C.DECISION_MONTHS
    L.append(f"- 決済済みシグナル(公式) {len(sig):,} / {C.DECISION_N:,} 件、経過 {months:.1f} / {C.DECISION_MONTHS} ヶ月")
    if not ready:
        L.append("- 判断時期に達していません。結論は出さず、記録だけ見ます。")
    elif ps is None or ps["n_days"] < 30:
        L.append("- 判断時期ですが、対照群との比較に必要な日数が足りません。記録を続けます。")
    else:
        lo, hi = ps["mean"] - 1.96 * ps["se"], ps["mean"] + 1.96 * ps["se"]
        verdict = "優位を確認(信頼区間の下限が0より上)" if lo > 0 else ("優位なし(信頼区間の上限が+0.1%以下)" if hi <= 0.1 else "継続(どちらとも言えない)")
        L.append(f"- 判定: **{verdict}** (差 {_f(ps['mean'])}%、95%信頼区間 [{_f(lo)}, {_f(hi)}])。実コスト(往復)が0.2%を超える場合は別途判断。")
    L.append("\n※ 損益はすべて理想的な約定(終値)・手数料前。実際の約定は約定表(data/fills.csv)で別に測ります。")
    text = "\n".join(L) + "\n"
    (C.REPORT / "archive").mkdir(parents=True, exist_ok=True)
    (C.REPORT / "latest.md").write_text(text, encoding="utf-8")
    (C.REPORT / "summary.md").write_text(f"# 予想記録 要点 {asof:%Y-%m-%d}\n\n" + "\n".join(S[1:]) + "\n", encoding="utf-8")
    (C.REPORT / "archive" / f"{asof:%Y-%m-%d}.md").write_text(text, encoding="utf-8")
    hist = {"asof": asof.strftime("%Y-%m-%d"), "n_pred_signal": npred_sig, "n_res_signal": len(sig), "n_res_control": len(ctl),
            "mean_signal": float(sig["return_pct"].mean()) if len(sig) else np.nan,
            "mean_control": float(ctl["return_pct"].mean()) if len(ctl) else np.nan,
            "paired_mean": ps["mean"] if ps else np.nan, "paired_se": ps["se"] if ps else np.nan,
            "paired_days": ps["n_days"] if ps else 0}
    return text, hist
