"""財務フィルターの影の記録(台帳 #26、事前登録メモ claude/fin-filter-shadow-prereg-v0-2026-12-10.md と v1)。
売買はしない。凍結仕様のシグナルに、J-Quants V2 無料プランの /v2/fins/summary(決算短信サマリー)を結びつけ、
「通る(営業利益>0 かつ 自己資本比率>=20%)」と「通らない」の成績を、同じ日どうしで比べる。
無料プランは12週間遅れなので、シグナル日から90日以上たったものにだけ結びつける。開示日 <= シグナル日 の最新の1件だけを使う。

  python -m src.fundamentals                       通常(毎日。新しく結びつけられる分だけ処理。キーがなければ何もしない)
  python -m src.fundamentals --show-columns 7203.T 項目名の確認(保存しない。成績は計算しない)
"""
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

# ---------- 財務フィルター(事前登録、固定) ----------
OP_MIN = 0.0                     # 営業利益 > 0
EQAR_MIN = 0.20                  # 自己資本比率 >= 20%
LAG_DAYS = 90                    # シグナル日からこの日数たってから結びつける(無料は12週間遅れ+余裕)
# レスポンスの項目名(V2の実際の名前は --show-columns で確認する。見つからなければ止まる)
DISC_CANDS = ["DiscDate", "DisclosedDate"]
OP_CANDS = ["OP", "OperatingProfit"]
EQAR_CANDS = ["EqAR", "EquityToAssetRatio"]
# ---------- 判定(事前登録の第4章) ----------
DIFF_MIN = 0.3                   # 日付をそろえた差 >= +0.3%点
COST = 0.2                       # 往復コスト(%)
SHARE_LO, SHARE_HI = 0.30, 0.90  # 「通る」群の割合
MIN_N = 1000                     # 結びつけた件数の下限(これ未満は判定不能)
MAX_MISSING = 0.25               # 財務が取れない割合の上限
WINDOW_DAYS = 365                # 評価する窓: 記録開始から12か月分のシグナル日
SEED = 20261210
API_CAP = 250                    # 1回の実行で呼ぶAPIの上限
SLEEP = 1.2

FLAG_COLS = ["id", "signal_date", "ticker", "disc_date", "op", "eqar", "flag", "note"]


class RateLimited(Exception):
    pass


class ColumnsMissing(Exception):
    pass


def code5(ticker):
    return ticker.replace(".T", "") + "0"


def jq_get(path, params, key):
    url = "https://api.jquants.com" + path + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"x-api-key": key})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as ex:
        if ex.code == 429:
            raise RateLimited(str(ex))
        raise


def fetch_fins(code, key):
    rows, pk = [], None
    while True:
        p = {"code": code}
        if pk:
            p["pagination_key"] = pk
        j = jq_get("/v2/fins/summary", p, key)
        rows += j.get("data", [])
        pk = j.get("pagination_key")
        if not pk:
            return rows
        time.sleep(SLEEP)


def _pick(cols, cands):
    for c in cands:
        if c in cols:
            return c
    return None


def compact(raw_rows):
    """生のレスポンスから、開示日・営業利益・自己資本比率だけの小さな表を作る。"""
    df = pd.DataFrame(raw_rows)
    if df.empty:
        return pd.DataFrame(columns=["disc_date", "op", "eqar"])
    cols = list(df.columns)
    dc, oc, ec = _pick(cols, DISC_CANDS), _pick(cols, OP_CANDS), _pick(cols, EQAR_CANDS)
    if not (dc and oc and ec):
        raise ColumnsMissing(cols)
    out = pd.DataFrame({"disc_date": pd.to_datetime(df[dc]).dt.strftime("%Y-%m-%d"),
                        "op": pd.to_numeric(df[oc], errors="coerce"),
                        "eqar": pd.to_numeric(df[ec], errors="coerce")})
    return out.dropna(subset=["op", "eqar"]).sort_values("disc_date").reset_index(drop=True)


def flag_for(fin, date):
    """fin: compact済みの表。開示日 <= シグナル日 の最新の1件から判定。なければ None。"""
    if fin is None or fin.empty:
        return None
    f = fin[fin["disc_date"] <= date]
    if f.empty:
        return None
    r = f.iloc[-1]
    eq = float(r["eqar"])
    if eq > 1.5:                               # パーセント表記なら比率にそろえる
        eq /= 100
    op = float(r["op"])
    return dict(disc_date=r["disc_date"], op=op, eqar=eq, flag=int(op > OP_MIN and eq >= EQAR_MIN))


def _read_csv(p, cols):
    if Path(p).exists() and Path(p).stat().st_size > 0:
        df = pd.read_csv(p, dtype={"id": str, "ticker": str, "signal_date": str, "disc_date": str, "fetched_on": str})
        for c in cols:
            if c not in df.columns:
                df[c] = pd.NA
        return df
    return pd.DataFrame(columns=cols)


def run(root, key=None, today=None, fetcher=None):
    """新しく結びつけられるシグナルを処理して data/fin_flags.csv に追記。戻り値: (新規件数, API呼び出し数, 取得できなかった銘柄数)"""
    root = Path(root)
    key = key or os.environ.get("JQUANTS_API_KEY")
    if not key and fetcher is None:
        print("JQUANTS_API_KEY がないため、財務の結びつけは行いません。")
        return 0, 0, 0
    fetcher = fetcher or (lambda code: fetch_fins(code, key))
    today = pd.Timestamp(today or pd.Timestamp.today().normalize())
    lim = (today - pd.Timedelta(days=LAG_DAYS)).strftime("%Y-%m-%d")
    pred = _read_csv(root / "data" / "predictions.csv", ["id", "group", "ticker", "signal_date", "official"])
    sig = pred[(pred["group"] == "signal") & (pred["signal_date"] <= lim)]
    flags = _read_csv(root / "data" / "fin_flags.csv", FLAG_COLS)
    pend = sig[~sig["id"].isin(flags["id"])]
    if pend.empty:
        print("財務: 結びつける対象はありません。")
        return 0, 0, 0
    fdir = root / "data" / "fins"
    fdir.mkdir(parents=True, exist_ok=True)
    calls, failed, new_rows, stop = 0, 0, [], False
    for t, g in pend.groupby("ticker"):
        cp = fdir / f"{t}.csv"
        cache = _read_csv(cp, ["disc_date", "op", "eqar", "fetched_on"]) if cp.exists() else None
        need_after = g["signal_date"].max()
        fresh = False
        if cache is not None and cache["fetched_on"].notna().any():
            got = pd.Timestamp(cache["fetched_on"].dropna().iloc[0])
            fresh = (got - pd.Timedelta(days=LAG_DAYS)).strftime("%Y-%m-%d") >= need_after   # この取得で、必要なシグナル日までの開示が入っている
        if not fresh:
            if calls >= API_CAP or stop:
                continue
            try:
                raw = fetcher(code5(t)); calls += 1
                fin = compact(raw)
            except RateLimited:
                print("API の回数制限。次回に続きます。"); stop = True; continue
            except ColumnsMissing as ex:
                print("財務の項目名が想定と違います。python -m src.fundamentals --show-columns 7203.T で確認し、*_CANDS を直してください。列:", ex)
                return 0, calls, failed
            except Exception as ex:                          # noqa: BLE001
                print(f"  {t}: 取得失敗 {ex}"); failed += 1; continue
            fin = fin.assign(fetched_on=today.strftime("%Y-%m-%d"))
            (fin if len(fin) else pd.DataFrame([{"disc_date": None, "op": np.nan, "eqar": np.nan, "fetched_on": today.strftime("%Y-%m-%d")}])).to_csv(cp, index=False)
            time.sleep(SLEEP)
        else:
            fin = cache
        fin = fin.dropna(subset=["disc_date"]).sort_values("disc_date")
        for r in g.itertuples():
            f = flag_for(fin, r.signal_date)
            if f is None:
                new_rows.append(dict(id=r.id, signal_date=r.signal_date, ticker=t, disc_date=None, op=np.nan, eqar=np.nan, flag=np.nan, note="no_record"))
            else:
                new_rows.append(dict(id=r.id, signal_date=r.signal_date, ticker=t, note="", **f))
    if new_rows:
        out = pd.concat([flags, pd.DataFrame(new_rows, columns=FLAG_COLS)], ignore_index=True) if len(flags) else pd.DataFrame(new_rows, columns=FLAG_COLS)
        out.to_csv(root / "data" / "fin_flags.csv", index=False)
    print(f"財務: 新規 {len(new_rows)} 件 / API {calls} 回 / 失敗 {failed} 銘柄")
    return len(new_rows), calls, failed


# ---------- 比較(レポート用) ----------
def paired_boot(j, n_boot=1000, seed=SEED):
    """日付ごとに、通る群の平均 − 通らない群の平均 を取り、日付をブートストラップ。両方ある日だけ。"""
    g = j.groupby(["signal_date", "flag"])["ret"].mean().unstack()
    if 1 not in g.columns or 0 not in g.columns:
        return None
    d = (g[1] - g[0]).dropna().values
    if len(d) < 2:
        return None
    rng = np.random.default_rng(seed)
    bs = np.array([rng.choice(d, len(d), replace=True).mean() for _ in range(n_boot)])
    return dict(days=len(d), mean=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))


def joined(store):
    """公式のシグナル×結果(始値約定)×財務フラグ。評価の窓(記録開始から12か月)の中だけ。"""
    root = Path(store.root)
    fl = _read_csv(root / "data" / "fin_flags.csv", FLAG_COLS)
    if fl.empty:
        return None, 0, 0
    p = store.pred[(store.pred["group"] == "signal") & (store.pred["official"].astype(int) == 1)]
    first = pd.Timestamp(store.pred["signal_date"].min())
    p = p[pd.to_datetime(p["signal_date"]) < first + pd.Timedelta(days=WINDOW_DAYS)]
    m = p[["id", "signal_date", "atr_pct"]].merge(fl[["id", "flag", "note"]], on="id")
    o = store.out[["id", "return_open_pct", "gap"]]
    m = m.merge(o, on="id", how="left")
    n_noflag = int(m["flag"].isna().sum())
    n_noret = int(m["return_open_pct"].isna().sum())
    m = m.dropna(subset=["flag", "return_open_pct"]).copy()
    m["flag"] = m["flag"].astype(float).astype(int)
    m["ret"] = m["return_open_pct"].astype(float)
    m["gap"] = m["gap"].astype(float)
    return m, n_noflag, n_noret


def fin_section(store, asof=None):
    L = ["## 財務フィルターの影の記録(台帳 #26・判定は12か月分がそろってから。途中の数字で判定しない)"]
    j, n_noflag, n_noret = joined(store)
    if j is None or len(j) == 0:
        first = pd.Timestamp(store.pred["signal_date"].min()) if len(store.pred) else None
        when = (first + pd.Timedelta(days=LAG_DAYS)).strftime("%Y-%m-%d") if first is not None else "記録開始から90日後"
        L.append(f"- まだ結びつけた件数がありません(最初の結びつけは {when} ごろ。無料プランの12週間遅れのため)。")
        return L
    L.append(f"- 結びつけた件数 {len(j):,}(財務が取れず除外 {n_noflag}、結果が未確定・始値約定の列なしで除外 {n_noret})。通る {int(j['flag'].sum()):,} / 通らない {int((j['flag'] == 0).sum()):,}")
    for nm, m in (("通る", j["flag"] == 1), ("通らない", j["flag"] == 0)):
        x = j[m]["ret"]
        if len(x):
            L.append(f"- {nm}: 平均 {x.mean():+.2f}% / 中央値 {x.median():+.2f}% / 勝率 {(x > 0).mean() * 100:.0f}% / ギャップ決済 {j[m]['gap'].mean() * 100:.0f}%(始値約定・コスト前)")
    r = paired_boot(j)
    if r is None:
        L.append("- 日付をそろえた差: まだ算出できません。")
        return L
    L.append(f"- 日付をそろえた差(通る−通らない): 平均 {r['mean']:+.2f}%点、95%区間 [{r['lo']:+.2f}, {r['hi']:+.2f}]、{r['days']}営業日")
    xs = j[j["flag"] == 1]["ret"]
    dates = sorted(j["signal_date"].unique())
    mid = dates[len(dates) // 2]
    h1, h2 = paired_boot(j[j["signal_date"] < mid]), paired_boot(j[j["signal_date"] >= mid])
    share = j["flag"].mean()
    miss = n_noflag / max(1, n_noflag + len(j) + n_noret)
    c1 = r["mean"] >= DIFF_MIN and r["lo"] > 0
    c2 = len(xs) > 0 and xs.mean() - COST > 0
    c3 = bool(h1 and h2 and h1["mean"] > 0 and h2["mean"] > 0)
    c4 = SHARE_LO <= share <= SHARE_HI
    L.append(f"- 基準(参考): 差≥+{DIFF_MIN}かつ下限>0 {'○' if c1 else '×'} / 通る群のコスト後>0 {'○' if c2 else '×'} / 前半・後半とも差>0 {'○' if c3 else '×'} / 通る群の割合 {share * 100:.0f}% が30〜90% {'○' if c4 else '×'}")
    if len(j) < MIN_N or miss > MAX_MISSING:
        L.append(f"- 判定不能の条件に該当(件数 {len(j):,} < {MIN_N:,}、または財務が取れない割合 {miss * 100:.0f}% > {MAX_MISSING * 100:.0f}%)。")
    return L


# ---------- 項目名の確認 ----------
def show_columns(ticker, key):
    raw = fetch_fins(code5(ticker), key)
    df = pd.DataFrame(raw)
    print(f"{ticker}: {len(df)}件")
    print("列:", list(df.columns))
    if len(df):
        print(df.head(2).T.to_string())
    try:
        c = compact(raw)
        print(f"\n事前登録の定義で読めた件数: {len(c)}(営業利益・自己資本比率・開示日がそろったもの)")
        print(c.tail(3).to_string())
    except ColumnsMissing as ex:
        print("\n項目名が想定(OP/EqAR/DiscDate など)と違います。上の列から、営業利益・自己資本比率(比率の表記)・開示日に当たる列を選び、成績を見る前に *_CANDS を直してください。")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    root = Path(__file__).resolve().parent.parent
    if argv and argv[0] == "--show-columns":
        key = os.environ.get("JQUANTS_API_KEY")
        if not key:
            print("JQUANTS_API_KEY がありません。"); return 1
        show_columns(argv[1] if len(argv) > 1 else "7203.T", key)
        return 0
    run(root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
