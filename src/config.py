"""設定。凍結仕様のパラメータは、実運用のデータで根拠ができるまで変更しない。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REPORT = ROOT / "report"

# ---- 凍結仕様(日本株逆張り・翌日引けエントリー) ----
TP_M, SL_M, HOLD = 4.0, 1.5, 15        # 利確=ATR×4.0、損切=ATR×1.5、最大15営業日
MIN_TURNOVER_OKU = 0.1                  # 20日平均売買代金(億円)の下限
LOOKBACK_DAYS = 430                     # 取得する暦日数(200日線の計算に十分な長さ)

# ---- シャドウ記録(判断には使わない): 事前登録ルールA/B。区切りは学習期間2015-21で固定済み ----
RULE_A = {"atr_pct": 2.59, "turnover_oku": 46.72}          # ATR%>2.59 かつ 売買代金>46.72億円
RULE_B = {"dist_ma200": 3.4, "ret20": -4.55}               # 200日線+3.4%超 かつ 20日リターン<=-4.55%

# ---- 運用の前提(候補リストの株数計算用。変えてよい) ----
CAPITAL_YEN = 200_000
SLOTS = 2

# ---- 記録・採点 ----
MAX_CONTROL = 60                        # 1日あたりの対照群の最大数
OFFICIAL_MAX_LATE_DAYS = 1              # 記録が2営業日以上遅れた予想は、公式の評価から除く
DECISION_N = 5000                       # 判断する決済済みシグナル件数(事前登録)
DECISION_MONTHS = 6                     # または、開始からの月数(早い方)
VOL_LOW, VOL_HIGH = 13.9, 19.3          # 日経20日実現ボラの区切り(学習期間の3分位)

# ---- 参考の成績の前提(記録・採点・判断には使わない) ----
COST_ROUNDTRIP_PCT = 0.2                # 往復コスト(%)の仮の値
PRICE_FINAL_JST = "15:50"               # これより前の記録は「取引終了前」とみなす(東証の終了15:30+Yahooの約20分の遅れ)

SIGNAL_NAMES = {1: "BB反発", 2: "IBS", 4: "イベント"}


def signal_types(mask: int) -> str:
    return "+".join(n for b, n in SIGNAL_NAMES.items() if mask & b) or "-"
