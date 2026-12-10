"""記録の保存。予想表・結果表は追記のみ(既存の行は書き換えない)。"""
import json
from pathlib import Path

import pandas as pd

PRED_COLS = ["id", "group", "ticker", "signal_date", "recorded_at", "late_days", "official",
             "signal_mask", "signal_types", "close_raw", "atr_raw", "atr_pct", "turnover_oku",
             "dist_ma200", "ret20", "ruleA", "ruleB", "exp_ret", "p_win",
             "vol20", "above200", "fx6", "universe_version"]
OUT_COLS = ["id", "group", "ticker", "signal_date", "entry_date", "exit_date", "exit_reason",
            "entry_px", "exit_px", "return_pct", "hold_days", "resolved_on",
            "exit_px_open", "return_open_pct", "gap"]
HIST_COLS = ["asof", "n_pred_signal", "n_res_signal", "n_res_control", "mean_signal", "mean_control",
             "paired_mean", "paired_se", "paired_days"]


def _read(path, cols):
    if Path(path).exists() and Path(path).stat().st_size > 0:
        df = pd.read_csv(path, dtype={"id": str, "ticker": str, "signal_date": str, "entry_date": str,
                                      "exit_date": str, "resolved_on": str, "recorded_at": str})
        for c in cols:
            if c not in df.columns:
                df[c] = pd.NA
        return df[cols]
    return pd.DataFrame(columns=cols)


class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.data = self.root / "data"
        self.data.mkdir(parents=True, exist_ok=True)
        self.pred = _read(self.data / "predictions.csv", PRED_COLS)
        self.out = _read(self.data / "outcomes.csv", OUT_COLS)
        self.hist = _read(self.data / "stats_history.csv", HIST_COLS)

    # ---- 状態 ----
    def load_state(self):
        p = self.data / "state.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def save_state(self, state):
        (self.data / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 追記 ----
    def add_predictions(self, rows):
        if not rows:
            return 0
        new = pd.DataFrame(rows, columns=PRED_COLS)
        new = new[~new["id"].isin(self.pred["id"])]
        if len(new):
            self.pred = new if self.pred.empty else pd.concat([self.pred, new], ignore_index=True)
        return len(new)

    def add_outcomes(self, rows):
        if not rows:
            return 0
        new = pd.DataFrame(rows, columns=OUT_COLS)
        new = new[~new["id"].isin(self.out["id"])]
        if len(new):
            self.out = new if self.out.empty else pd.concat([self.out, new], ignore_index=True)
        return len(new)

    def add_history(self, row):
        df = pd.DataFrame([row], columns=HIST_COLS)
        self.hist = df if self.hist.empty else pd.concat([self.hist[self.hist["asof"] != row["asof"]], df], ignore_index=True)

    def open_predictions(self):
        return self.pred[~self.pred["id"].isin(self.out["id"])]

    def save(self):
        self.pred.to_csv(self.data / "predictions.csv", index=False)
        self.out.to_csv(self.data / "outcomes.csv", index=False)
        self.hist.to_csv(self.data / "stats_history.csv", index=False)
