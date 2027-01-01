"""VALUE-001 をテンのPCで動かす。PLAN.md を参照。

  python pc.py check     足りないデータ・空きメモリ・かかる時間を調べる(成績は計算しない)
  python pc.py run       計算する。途中で Ctrl+C で止めたら、同じ行でもう一度(続きから)

~/stock-research/data_std を読むだけで、stock-research には何も書かない。途中の株価は cache/ に置き、終わったら消す。
"""
import json, math, shutil, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
START, END = "2016-12-26", "2026-09-18"
PERIODS = {"探索": ("2018-02-28", "2021-12-30"), "確認": ("2022-01-04", "2024-09-20"), "参考": ("2024-09-24", "2026-09-18")}
ETF, MONTHS, POOL, RUNS, CHUNK = "13210", (2, 5, 8, 11), 20, 200, 100
IDEAS = ["V1", "V2", "V3", "V4", "V5", "V6"]
NUM = ["OP", "NP", "Eq", "TA", "CFO", "FOP", "FNP", "NxFOP", "NxFNp"]
TXT = ["Code", "DiscDate", "DocType", "CurPerType", "CurFYEn", "NxtFYEn"]
NEED = {"bars": ["Code", "O", "C", "Va", "AdjFactor"], "master": ["Code", "ProdCat"], "valuation": ["Code", "MktCap"], "fins": TXT + NUM}


def read(path, cols):
    f = pq.ParquetFile(path); have = set(f.schema_arrow.names)
    d = f.read(columns=[c for c in cols if c in have], use_threads=False).to_pandas()
    for c in cols:
        if c not in d: d[c] = np.nan
    return d[d["Code"].notna()] if "Code" in cols else d


def num(s): return pd.to_numeric(s, errors="coerce").to_numpy(float)
def stocks(root, d):
    m = read(root / "master" / f"{d}.parquet", NEED["master"])
    return set(m.loc[m["ProdCat"].astype(str).str.replace(".0", "", regex=False).str.zfill(3) == "011", "Code"].astype(str))


def business_days(root):
    c = pd.read_parquet(root / "calendar.parquet", columns=["Date", "HolDiv"])
    d = c.loc[c["HolDiv"].astype(str).str[:1].isin(["1", "2"]), "Date"].astype(str).str[:10]
    return sorted(x for x in set(d) if START <= x <= END and x != "2020-10-01")


def month_ends(days): return [a for a, b in zip(days, days[1:]) if a[:7] != b[:7]]


# ------------------------------------------------ 株価を日×銘柄の表にする(続きから動かせる)
def prepare(root, cache, days):
    """調整後の始値・終値、実際の終値、売買代金。AdjFactor は過去から掛けるので、先の分割は使わない。"""
    cache.mkdir(parents=True, exist_ok=True); (cache / ".gitignore").write_text("*\n")
    fc = cache / "codes.json"
    if not fc.exists():
        s = set().union(*(stocks(root, d) for d in [days[0], *month_ends(days), days[-1]]))
        fc.write_text(json.dumps([ETF, *sorted(s - {ETF})]))
    codes = pd.Index(json.loads(fc.read_text())); shape = (len(days), len(codes))
    arr = {}
    for k in ("open", "close", "raw", "va"):
        p = cache / f"{k}.npy"
        arr[k] = np.lib.format.open_memmap(p, mode="r+" if p.exists() else "w+", dtype="f4", shape=shape)
    st = cache / "state.npz"
    t0, A = 0, np.ones(len(codes))
    if st.exists():
        z = np.load(st); t0, A = int(z["t"]), z["A"]
    began = time.time()
    for t in range(t0, len(days)):
        b = read(root / "bars" / f"{days[t]}.parquet", NEED["bars"]); j = codes.get_indexer(b["Code"].astype(str)); ok = j >= 0
        v = {k: np.full(len(codes), np.nan) for k in ("O", "C", "Va", "AdjFactor")}
        for k in v: v[k][j[ok]] = num(b[k])[ok]
        f = v["AdjFactor"]
        if t and days[t - 1] < "2020-10-01" < days[t] and (root / "bars/2020-10-01.parquet").exists():
            e = read(root / "bars/2020-10-01.parquet", ["Code", "AdjFactor"]); q = codes.get_indexer(e["Code"].astype(str)); g = num(e["AdjFactor"])
            for i, x in zip(q, g):
                if i >= 0 and x > 0: A[i] *= x
        A *= np.where(f > 0, f, 1.0)
        good = (v["O"] > 0) & (v["C"] > 0)
        arr["open"][t], arr["close"][t] = np.where(good, v["O"] / A, np.nan), np.where(good, v["C"] / A, np.nan)
        arr["raw"][t], arr["va"][t] = np.where(good, v["C"], np.nan), np.nan_to_num(v["Va"])
        if (t + 1) % CHUNK == 0 or t + 1 == len(days):
            for a in arr.values(): a.flush()
            np.savez(cache / "state_tmp.npz", t=t + 1, A=A); (cache / "state_tmp.npz").replace(st)
            print(f"  株価 {t + 1}/{len(days)}日  残り約{(time.time() - began) / (t + 1 - t0) * (len(days) - t - 1) / 60:.1f}分", flush=True)
    return codes, arr


def load_fins(root):
    fs = sorted(p for p in (root / "fins").glob("*.parquet") if START <= p.stem <= END); out = []
    for p in fs:
        d = read(p, NEED["fins"])
        doc = d["DocType"].astype(str); d = d[doc.str.contains("FinancialStatements|EarnForecastRevision")]
        if len(d) == 0: continue
        ym = lambda s: pd.to_numeric(s.astype(str).str[:4], errors="coerce") * 12 + pd.to_numeric(s.astype(str).str[5:7], errors="coerce")  # noqa: E731
        fy = ym(d["CurFYEn"]); nx = ym(d["NxtFYEn"]).fillna(fy + 12)
        x = pd.DataFrame({"code": d["Code"].astype(str), "day": np.maximum(d["DiscDate"].astype(str).str[:10], p.stem), "fy": fy, "nx": nx,
                          "stmt": d["DocType"].astype(str).str.contains("FinancialStatements"),
                          "per": d["CurPerType"].astype(str).map({"1Q": 1, "2Q": 2, "3Q": 3, "4Q": 4, "5Q": 5, "FY": 9})})
        for c in NUM: x[c] = num(d[c])
        out.append(x[x["fy"].notna()])
    f = pd.concat(out, ignore_index=True); full = f["stmt"] & (f["per"] == 9)
    f["tgt"] = np.where(full, f["nx"], f["fy"]); f["fop"] = np.where(full, f["NxFOP"], f["FOP"]); f["fnp"] = np.where(full, f["NxFNp"], f["FNP"])
    return f.sort_values("day", kind="stable").reset_index(drop=True)


def forecast(f):
    """いちばん新しい期の会社予想。書かれていない項目は、同じ期の前の値。新しい期の予想を出していない会社は、終わった期の予想を使わない。"""
    x = f[f["fop"].notna() | f["fnp"].notna()]
    x = x[x["tgt"] >= x["code"].map(f.groupby("code")["tgt"].max())]
    g = x.groupby(["code", "tgt"])[["fop", "fnp"]].last().reset_index()
    return g.groupby("code").tail(1).set_index("code")


def known(f, d):
    """d より前の日に発表された決算だけから、銘柄ごとの値。"""
    f = f[(f["day"] < d) & (f["day"] >= str(pd.Timestamp(d) - pd.Timedelta(days=1100))[:10])]
    s = f[f["stmt"] & f["per"].notna()].groupby(["code", "fy", "per"])[["OP", "NP", "Eq", "TA", "CFO"]].last().reset_index()
    new = s.groupby("code").tail(1).set_index("code")
    prev = s.set_index(["code", "fy", "per"])["OP"].reindex(pd.MultiIndex.from_arrays([new.index, new["fy"] - 12, new["per"]])).to_numpy()
    full = s[s["per"] == 9].groupby("code").tail(1).set_index("code")
    now, old = forecast(f), forecast(f[f["day"] < str(pd.Timestamp(d) - pd.Timedelta(days=90))[:10]]).reindex(forecast(f).index)
    r = pd.DataFrame({"eq": new["Eq"], "ta": new["TA"], "op_yoy": np.where(prev > 0, new["OP"] / prev - 1, np.nan)}, index=new.index)
    r["np"], r["cfo"] = full["NP"], full["CFO"]
    r = r.join(pd.DataFrame({"fnp": now["fnp"], "rev": np.where((old["tgt"] == now["tgt"]) & (old["fop"] > 0), now["fop"] / old["fop"] - 1, np.nan)}, index=now.index), how="outer")
    return r


def choose(root, f, codes, arr, days, t):
    """t の終値までで決める候補。戻り値: 対象の銘柄の番号、案ごとの候補の番号(良い順)。"""
    d, lo = days[t], max(0, t - 19)
    va = np.asarray(arr["va"][lo:t + 1]).mean(axis=0) if t >= 19 else np.zeros(len(codes)); raw = np.asarray(arr["raw"][t])
    ok = (raw >= 100) & (raw <= 2000) & (va >= 1e8) & codes.isin(stocks(root, d)) & (codes != ETF)
    u = pd.DataFrame(index=codes[ok]).join(known(f, d))
    v = read(root / "valuation" / f"{d}.parquet", NEED["valuation"]); cap = pd.Series(num(v["MktCap"]) * 1e6, index=v["Code"].astype(str))
    cap = cap[~cap.index.duplicated()].reindex(u.index); cap = cap.where(cap > 0)
    c = np.asarray(arr["close"][max(0, t - 250):t + 1, :])[:, ok]
    with np.errstate(invalid="ignore", divide="ignore"):
        lr = np.diff(np.log(c), axis=0)
    u["vol"] = np.where(np.isfinite(lr).sum(axis=0) >= 200, pd.DataFrame(lr).std().to_numpy(), np.nan)
    R = pd.concat([(u["fnp"] / cap).rank(pct=True), (u["eq"] / cap).rank(pct=True), (u["cfo"] / cap).rank(pct=True)], axis=1)
    val = R.mean(axis=1).where(R.notna().sum(axis=1) >= 2); third = val.rank(pct=True) > 2 / 3
    g = (u["op_yoy"].rank(pct=True) + u["rev"].fillna(0).rank(pct=True)) / 2
    S = {"V1": val, "V2": val.where((u["op_yoy"] > 0) & (u["fnp"] > 0)), "V3": u["rev"].where(third & (u["rev"] >= .03)),
         "V4": val.where((u["np"] > 0) & (u["cfo"] > 0) & (u["eq"] / u["ta"] >= .4)), "V5": g.where(u["op_yoy"] > 0), "V6": (-u["vol"]).where(third)}
    pos = pd.Series(np.flatnonzero(ok), index=u.index)
    return pos.to_numpy(), {k: pos[s.dropna().sort_values(ascending=False, kind="stable").index[:POOL]].to_numpy() for k, s in S.items()}


# ------------------------------------------------ 売買の再現
def segments(days, a, b):
    """組み替えの (決める日, 買う日, 次に組み替える日か期間の最後)。"""
    i0, i1 = next(i for i, d in enumerate(days) if d >= a), max(i for i, d in enumerate(days) if d <= b)
    buy = [i0] + [i + 1 for i in range(i0, i1) if days[i][:7] != days[i + 1][:7] and int(days[i][5:7]) in MONTHS]
    return [(x - 1, x, y) for x, y in zip(buy, buy[1:] + [i1])]


def relatives(arr, s, e, idx, last):
    """買う日 s の始値を1とした毎日の終値。最後の行は e の始値(期間の最後だけ終値)。値が付かない日は前の値。"""
    o = np.asarray(arr["open"][s])[idx].astype(float)
    c = np.asarray(arr["close"][s:e + 1])[:, idx].astype(float)
    if not last: c[-1] = np.asarray(arr["open"][e])[idx]
    return pd.DataFrame(c / o).ffill().to_numpy()


def simulate(R, picks, w, cost):
    """R: 区間ごとの(番号→列, 相対値)。picks: 区間ごとの (回, 枠) の番号(-1 は空き)。毎日の資産 (日, 回)。"""
    n, k = picks[0].shape; eq = np.ones(n); out = []; prev = [dict() for _ in range(n)]
    for (col, rel), P in zip(R, picks):
        turn, x = np.zeros(n), np.zeros((len(rel), n))
        cols = np.where(P >= 0, col[np.maximum(P, 0)], -1)
        for s in range(k):
            h = cols[:, s] >= 0; x[:, h] += w / k * (rel[:, cols[h, s]] - 1)
        for r in range(n):
            now = {p: w / k for p in P[r] if p >= 0}; q = prev[r]
            turn[r] = sum(abs(now.get(p, 0) - q.get(p, 0)) for p in now.keys() | q.keys())
            g = 1 + x[-1, r]; prev[r] = {p: v * rel[-1, col[p]] / g for p, v in now.items()}
        eq0 = eq * (1 - turn * cost); path = eq0 * (1 + x); out.append(path[:-1]); eq = path[-1]
    out.append(eq[None] * (1 - np.array([sum(q.values()) for q in prev]) * cost))
    return np.concatenate(out)


def draw(pools, slots, rng, runs=RUNS):
    """候補から無作為に持つ。候補に残る間は持ち続ける。"""
    cur, out = [[] for _ in range(runs)], []
    for p in pools:
        s, P = set(p.tolist()), np.full((runs, slots), -1)
        for r in range(runs):
            keep = [x for x in cur[r] if x in s]
            rest = [x for x in rng.permutation(p).tolist() if x not in keep][:slots - len(keep)]
            cur[r] = keep + rest; P[r, :len(cur[r])] = cur[r]
        out.append(P)
    return out


def nw_p(x, lag=20):
    x = x[np.isfinite(x)]; m, e = x.mean(), x - x.mean(); s = e @ e
    for k in range(1, lag + 1): s += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k])
    return m, .5 * math.erfc(m / (math.sqrt(max(s, 1e-18)) / len(x)) / math.sqrt(2))


def measure(eq, dd, yrs):
    e = np.vstack([np.ones(eq.shape[1]), eq]); y = pd.DataFrame(eq).groupby([d[:4] for d in dd]).last().to_numpy(); y = np.vstack([np.ones(eq.shape[1]), y])
    return {"年平均": e[-1] ** (1 / yrs) - 1, "最大下落": (e / np.maximum.accumulate(e) - 1).min(axis=0), "最悪の年": (y[1:] / y[:-1] - 1).min(axis=0), "合計": e[-1] - 1}


def evaluate(root, f, codes, arr, days, period, names, C):
    a, b = PERIODS[period]; seg = segments(days, a, b); dd = days[seg[0][1]:seg[-1][2] + 1]
    yrs = (pd.Timestamp(b) - pd.Timestamp(a)).days / 365.25
    R, uni, pools = [], [], {k: [] for k in names}
    for n, (t, s, e) in enumerate(seg):
        if t not in C:
            C[t] = choose(root, f, codes, arr, days, t)
        o = np.asarray(arr["open"][s]); can = lambda x: x[np.isfinite(o[x])]  # noqa: E731
        u = can(C[t][0]); idx = np.r_[u, 0]; col = np.full(len(codes), -1); col[idx] = np.arange(len(idx))
        R.append((col, relatives(arr, s, e, idx, n == len(seg) - 1))); uni.append(u)
        for k in names: pools[k].append(can(C[t][1][k]))
        print(f"  {period} {days[t]} 対象{len(u)}銘柄 " + " ".join(f"{k}:{len(pools[k][-1])}" for k in names), flush=True)
    line = lambda P, w=1.0, c=.001: simulate(R, P, w, c)  # noqa: E731
    ret = lambda q: np.diff(np.r_[1.0, q]) / np.r_[1.0, q][:-1]  # noqa: E731
    full = lambda ps, m: [np.r_[p[:m], np.full(max(0, m - len(p)), -1)][None] for p in ps]  # noqa: E731
    etf = [np.array([[0]]) for _ in seg]; M = max(map(len, uni))
    # 対象の等金額平均: 枠の数を、その時の銘柄数に合わせる
    U, q0 = [], 1.0
    for (col, rel), u in zip(R, uni):
        x = np.nanmean(rel[:, col[u]], axis=1); U.append(q0 * x[:-1]); q0 *= x[-1]
    ru, re = ret(np.r_[np.concatenate(U), q0]), ret(line(etf, c=0)[:, 0])
    rng = np.random.default_rng(1)
    base = {k: float(measure(line(etf, w, c), dd, yrs)[m][0]) for k, w, c, m in (("ETF年平均", 1, 0, "年平均"), ("ETF最大下落", 1, 0, "最大下落"), ("ETF最悪の年", 1, 0, "最悪の年"),
            ("ETF70%年平均", .7, .001, "年平均"), ("ETF70%年平均0.4", .7, .002, "年平均"), ("ETF70%最大下落", .7, .001, "最大下落"))}
    rnd = measure(line(draw(uni, 5, rng), .7), dd, yrs); base["無作為5枠70%年平均"] = float(np.median(rnd["年平均"])); rows = []
    for k in names:
        pk = full(pools[k], POOL); n = [len(p) for p in pools[k]]
        # 候補が20に足りない回は、ある分だけで等金額(空きは作らない)
        q, legs = 1.0, []; path = []; prev = {}
        for (col, rel), p in zip(R, pools[k]):
            if len(p) == 0: path.append(np.full(len(rel) - 1, q)); prev = {}; continue
            r = rel[:, col[p]]; x = r.mean(axis=1); now = {i: 1 / len(p) for i in p}
            q *= 1 - .001 * sum(abs(now.get(i, 0) - prev.get(i, 0)) for i in now.keys() | prev.keys()); path.append(q * x[:-1]); q *= x[-1]
            legs += [(i, v - rel[-1, col[0]]) for i, v in zip(p, r[-1])]; prev = {i: v / len(p) / x[-1] for i, v in zip(p, r[-1])}
        rk = ret(np.r_[np.concatenate(path), q * (1 - .001 * sum(prev.values()))])
        (da, pa), (db, pb) = nw_p(rk - re), nw_p(rk - ru)
        L = pd.DataFrame(legs, columns=["i", "x"]); top = L.groupby("i")["x"].sum().nlargest(5).index
        row = {"案": k, "候補の数(最小)": min(n), "ETFとの差(年%)": da * 24500, "平均との差(年%)": db * 24500, "p": max(pa, pb), "上位5銘柄除く差": L.loc[~L["i"].isin(top), "x"].mean() * 100}
        for sl in (5, 2):
            P = draw(pools[k], sl, np.random.default_rng(7))
            for w in (.7, 1.0):
                m = measure(line(P, w), dd, yrs); tag = f"{sl}枠{int(w * 100)}%"
                row |= {f"{tag} {x}": float(np.median(m[x])) for x in ("年平均", "最大下落", "最悪の年")}
                if tag == "5枠70%":
                    row |= {"プラスの回": float((m["合計"] > 0).mean()), "無作為での順位": float((rnd["年平均"] < np.median(m["年平均"])).mean()),
                            "5枠70% 年平均0.4": float(np.median(measure(line(P, w, .002), dd, yrs)["年平均"]))}
        rows.append(row)
    return base, pd.DataFrame(rows).set_index("案")


def main(root, cache, out):
    days = business_days(root); print(f"営業日 {len(days)}  {days[0]}〜{days[-1]}", flush=True)
    codes, arr = prepare(root, cache, days); print("決算を読んでいます", flush=True); f = load_fins(root); C, L = {}, []
    def say(*x):
        s = " ".join(map(str, x)); L.append(s); print(s, flush=True)
    def show(name, r):
        say(f"\n【{name}】", json.dumps({k: round(v, 4) for k, v in r[0].items()}, ensure_ascii=False)); say(r[1].T.round(4).to_string())
    ev = lambda p, n: evaluate(root, f, codes, arr, days, p, n, C)  # noqa: E731
    E = ev("探索", IDEAS); show("探索", E); x = E[1]
    go = list(x[(x["ETFとの差(年%)"] > 0) & (x["平均との差(年%)"] > 0) & (x["5枠70% 最大下落"] >= -.30) & (x["5枠70% 年平均"] > 0)].sort_values("p").index[:3])
    say("\n確認へ進むもの:", "、".join(go) or "なし")
    if go:
        K, Z = ev("確認", go), ev("参考", go); show("確認", K); show("参考", Z); k, z = K[1], Z[1]
        run, h = 0, {}
        for i, n in enumerate(k["p"].sort_values().index): run = max(run, min(1, k.loc[n, "p"] * (len(go) - i))); h[n] = run
        for n in go:
            a = k.loc[n]; v = {"1 p": h[n] < .05, "2 コスト0.4%でETFに勝つ": a["5枠70% 年平均0.4"] > K[0]["ETF70%年平均0.4"],
                 "3 最大下落": min(x.loc[n, "5枠70% 最大下落"], a["5枠70% 最大下落"], z.loc[n, "5枠70% 最大下落"]) >= -.30,
                 "4 最悪の年": min(a["5枠70% 最悪の年"], z.loc[n, "5枠70% 最悪の年"]) >= -.15, "5 運": a["プラスの回"] >= .9 and a["無作為での順位"] >= .9,
                 "6 上位5銘柄除く": a["上位5銘柄除く差"] > 0, "7 参考": z.loc[n, "ETFとの差(年%)"] > 0 and z.loc[n, "平均との差(年%)"] > 0}
            say(n, "仮合格(再検証待ち)" if all(v.values()) else "不合格", "、".join(f"{i}{'○' if j else '×'}" for i, j in v.items()))
    out.write_text("\n".join(L) + "\n", encoding="utf-8"); del arr; shutil.rmtree(cache)
    print(f"\n終わりました。結果: {out}\n途中の株価は消しました。上の【探索】から下を全部コピーして貼ってください。")
    return E, go


def check(root):
    if not (root / "calendar.parquet").exists(): print("データが見つかりません:", root); return
    days = business_days(root); ends = [d for d in month_ends(days) if int(d[5:7]) in MONTHS or d in ("2021-12-30", "2024-09-20")] + ["2018-02-27", "2024-09-20"]
    print("営業日", len(days), days[0], "〜", days[-1]); bad = False
    for k, need in NEED.items():
        want = days if k in ("bars", "fins") else sorted({*month_ends(days), days[0], days[-1]} if k == "master" else ends)
        lack = [d for d in want if not (root / k / f"{d}.parquet").exists()]; have = set()
        for d in days[::max(1, len(days) // 30)]:
            p = root / k / f"{d}.parquet"
            if p.exists(): have |= set(pq.ParquetFile(p).schema_arrow.names)
        miss = [c for c in need if c not in have]; bad |= bool(lack or miss)
        print(f"{k}: 足りない日 {len(lack)}{lack[:3] or ''}  足りない項目 {miss or 'なし'}")
    p = [root / "bars" / f"{d}.parquet" for d in days[-60:]]; p = [x for x in p if x.exists()]; t = time.time(); codes = set()
    for x in p: codes |= set(read(x, NEED["bars"])["Code"].astype(str))
    one = (time.time() - t) / max(1, len(p)); print("日経225ETF(1321):", "あり" if ETF in codes else "なし"); bad |= ETF not in codes
    mem = next((int(s.split()[1]) / 1e6 for s in open("/proc/meminfo") if s.startswith("MemAvailable")), 0)
    print(f"使えるメモリ {mem:.1f} GB、ディスクの空き {shutil.disk_usage(HERE).free / 1e9:.1f} GB\n本番の見込み 約{(one * 1.5 * len(days) + 240) / 60:.0f}分")
    print("→ 準備よし" if not bad else "→ 足りないものがあります。この画面を貼ってください")


if __name__ == "__main__":
    root = Path(sys.argv[2]).expanduser() if len(sys.argv) > 2 else Path("~/stock-research/data_std").expanduser()
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "check": check(root)
    elif cmd == "run":
        try: main(root, HERE / "cache", HERE / "result.txt")
        except KeyboardInterrupt: print("\n止めました。同じ行をもう一度貼ると、続きから動きます。")
    else: print(__doc__)
