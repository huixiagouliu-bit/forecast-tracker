"""毎回の処理: 結果の判定(採点)→今日のシグナルと対照群の記録。"""
import datetime as dt

import numpy as np
import pandas as pd

from . import config as C
from .exits import find_exit
from .indicators import is_control_candidate, is_signal_row


def trading_calendar(prepared, min_share=0.5):
    """銘柄の半分以上にデータがある日を営業日とする。"""
    ser = pd.concat([pd.Series(1, index=df.index) for df in prepared.values()])
    cnt = ser.groupby(level=0).sum()
    return list(cnt[cnt >= min_share * len(prepared)].sort_index().index)


class Pipeline:
    def __init__(self, store, universe_version, priors, prepared, cal, regime_fn):
        self.store, self.uv, self.priors = store, universe_version, priors
        self.prepared, self.cal, self.regime_fn = prepared, cal, regime_fn
        self.pos = {d: i for i, d in enumerate(cal)}

    # ---------------- 結果の判定 ----------------
    def resolve(self, d):
        rows = []
        for r in self.store.open_predictions().itertuples():
            df = self.prepared.get(r.ticker)
            if df is None:
                continue
            dd = df.loc[:d]
            sd = pd.Timestamp(r.signal_date)
            if len(dd) == 0 or sd not in dd.index:
                continue
            i = dd.index.get_loc(sd)
            res = find_exit(dd["o"].values, dd["h"].values, dd["l"].values, dd["c"].values, dd["atr"].values[i], i)
            base = dict(id=r.id, group=r.group, ticker=r.ticker, signal_date=r.signal_date, resolved_on=d.strftime("%Y-%m-%d"))
            if res["status"] == "done":
                ei, xi = res["entry_i"], res["exit_i"]
                rows.append({**base, "entry_date": dd.index[ei].strftime("%Y-%m-%d"), "exit_date": dd.index[xi].strftime("%Y-%m-%d"),
                             "exit_reason": res["reason"], "entry_px": res["entry"], "exit_px": res["exit_px"],
                             "return_pct": round((res["exit_px"] / res["entry"] - 1) * 100, 4), "hold_days": xi - ei,
                             "exit_px_open": res["exit_px_open"], "gap": res["gap"],
                             "return_open_pct": round((res["exit_px_open"] / res["entry"] - 1) * 100, 4)})
            elif res["status"] == "invalid":
                rows.append({**base, "entry_date": None, "exit_date": None, "exit_reason": "INVALID",
                             "entry_px": np.nan, "exit_px": np.nan, "return_pct": np.nan, "hold_days": np.nan})
            else:   # open: データが長く途絶えた銘柄(上場廃止など)は MISSING として除外
                last = dd.index[-1]
                if d in self.pos and last in self.pos and self.pos[d] - self.pos[last] > 10:
                    rows.append({**base, "entry_date": None, "exit_date": last.strftime("%Y-%m-%d"), "exit_reason": "MISSING",
                                 "entry_px": np.nan, "exit_px": np.nan, "return_pct": np.nan, "hold_days": np.nan})
        self.store.add_outcomes(rows)
        return rows

    # ---------------- 予想の記録 ----------------
    def generate(self, d, asof):
        late = self.pos[asof] - self.pos[d]
        st = self.store
        open_p = st.open_predictions()
        open_sig = set(open_p.loc[open_p["group"] == "signal", "ticker"])
        open_ctl = set(open_p.loc[open_p["group"] == "control", "ticker"])
        o = st.out
        last_exit_sig = o[o["group"] == "signal"].dropna(subset=["exit_date"]).groupby("ticker")["exit_date"].max().to_dict()
        last_exit_ctl = o[o["group"] == "control"].dropna(subset=["exit_date"]).groupby("ticker")["exit_date"].max().to_dict()
        ds = d.strftime("%Y-%m-%d")
        vol20, above, fx6 = self.regime_fn(d)
        sig_rows, ctl_cands, sig_set = [], [], set()
        for t, df in self.prepared.items():
            if d not in df.index:
                continue
            row = df.loc[d]
            if is_signal_row(row):
                sig_set.add(t)
                if t in open_sig or last_exit_sig.get(t, "") >= ds:
                    continue          # 保有中(バックテストと同じ連鎖ルール)
                sig_rows.append((t, row))
            elif is_control_candidate(row):
                if t in open_ctl or last_exit_ctl.get(t, "") >= ds:
                    continue
                ctl_cands.append((t, row))
        preds = [self._pred_row("signal", t, row, d, late, vol20, above, fx6) for t, row in sig_rows]
        if sig_rows:
            n_ctl = min(len(sig_rows), C.MAX_CONTROL, len(ctl_cands))
            rng = np.random.RandomState(int(d.strftime("%Y%m%d")))
            pick = rng.choice(len(ctl_cands), size=n_ctl, replace=False) if n_ctl > 0 else []
            preds += [self._pred_row("control", ctl_cands[k][0], ctl_cands[k][1], d, late, vol20, above, fx6) for k in sorted(pick)]
        self.store.add_predictions(preds)
        return preds

    def _pred_row(self, group, t, row, d, late, vol20, above, fx6):
        mask = int(row["mask"]) if group == "signal" else 0
        pr = self.priors.get(mask, {})
        a_ok = bool(row["atr_pct"] > C.RULE_A["atr_pct"] and row["turnover"] > C.RULE_A["turnover_oku"])
        b_ok = bool(np.isfinite(row["dist_ma200"]) and np.isfinite(row["ret20"])
                    and row["dist_ma200"] > C.RULE_B["dist_ma200"] and row["ret20"] <= C.RULE_B["ret20"])
        ds = d.strftime("%Y-%m-%d")
        return {"id": f"{ds}_{t}_{group[0].upper()}", "group": group, "ticker": t, "signal_date": ds,
                "recorded_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "late_days": late, "official": int(late <= C.OFFICIAL_MAX_LATE_DAYS),
                "signal_mask": mask, "signal_types": C.signal_types(mask) if group == "signal" else "control",
                "close_raw": round(float(row["raw_close"]), 2), "atr_raw": round(float(row["atr_raw"]), 3),
                "atr_pct": round(float(row["atr_pct"]), 3), "turnover_oku": round(float(row["turnover"]), 3),
                "dist_ma200": round(float(row["dist_ma200"]), 2) if np.isfinite(row["dist_ma200"]) else np.nan,
                "ret20": round(float(row["ret20"]), 2) if np.isfinite(row["ret20"]) else np.nan,
                "ruleA": int(a_ok), "ruleB": int(b_ok),
                "exp_ret": pr.get("exp_ret", np.nan), "p_win": pr.get("p_win", np.nan),
                "vol20": vol20, "above200": above, "fx6": fx6, "universe_version": self.uv}

    # ---------------- 日付ごとの処理 ----------------
    def process_date(self, d, asof):
        res = self.resolve(d)
        preds = self.generate(d, asof)
        return res, preds
