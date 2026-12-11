# -*- coding: utf-8 -*-
"""学習〜2022年 / 検証 2023〜2024年 / テスト 2025・2026年 の完全分割バックテスト。

学習期間だけでモデル（能力・採点・展開効果）を作り、検証期間で混合の重み・段階ごとの判定・単勝の期待値基準を決め、
テスト期間は何も変えずに当てはめる。的中率・回収率は実際の払戻（payouts）で計算する。
印は推定勝率の順（◎○▲△△）。複勝・ワイド・馬連などの発売中オッズは過去データに無いので、期待値で選ぶのは単勝だけ。
"""
import itertools
import numpy as np
import pandas as pd
from . import scenarios, scorefit, data
from .models import Engine, complete_races, race_softmax, CLogit
from .jsonio import dump
from .config import OUT_DIR

TRAIN_END, VAL, TEST = 2022, (2023, 2024), (2025, 2026)


def _blend_fit(v):
    v = v.copy(); v["tier"] = v["seg"].str.split("・").str[2]
    X = scorefit._X
    def fit(t):
        c = CLogit(l2=0.1); c.miss_cols = np.array([], int); return c.fit(X(t), t["race_id"].to_numpy(), (t["fin"] == 1).to_numpy(int))
    return v, X, fit


def build_predictions(df):
    d = complete_races(df[df["year"] >= 2016])
    tr = d[d["year"] <= TRAIN_END]
    ev = d[d["year"] > TRAIN_END].copy()
    print(f"学習 {tr['race_id'].nunique()}R（2016〜{TRAIN_END}） / 検証+テスト {ev['race_id'].nunique()}R", flush=True)
    eng = Engine().fit(tr)
    ev = ev.join(eng.predict(ev))
    E = scenarios.learn_effects(df[df["year"] <= TRAIN_END])
    dtr = scorefit.prepare(tr, E); dev = scorefit.prepare(ev, E)
    sm = scorefit.ScoreModel().fit(dtr)
    tot, _ = sm.total(dev, True)
    val = dev["year"].isin(VAL).to_numpy()
    best_t = min((0.6, 0.8, 1.0, 1.2, 1.5), key=lambda t: -np.log(np.clip(race_softmax(t * tot[val], dev.loc[val, "race_id"].to_numpy())[(dev.loc[val, "fin"] == 1).to_numpy()], 1e-4, 1)).mean())
    ev["p_score_seg"] = race_softmax(best_t * tot, ev["race_id"].to_numpy())
    ev["seg"] = dev["seg"].to_numpy()
    ev["p_market"] = ev["mkt"]
    # 市場＋能力（以前の採用モデル）：混合比は検証期間で決める
    v = ev[ev["year"].isin(VAL)]
    c2 = CLogit(l2=0.1); c2.miss_cols = np.array([], int)
    c2.fit(np.column_stack([np.log(v["p_ability"]), v["log_mkt"]]), v["race_id"].to_numpy(), (v["fin"] == 1).to_numpy(int))
    ev["p_stack"] = race_softmax(c2.score(np.column_stack([np.log(ev["p_ability"]), ev["log_mkt"]])), ev["race_id"].to_numpy())
    # 3者の段階別混合：2023年で当てはめ→2024年で判定、その後 2023〜2024年で当てはめ直してテストへ
    vv, X, fit = _blend_fit(ev)
    v23, v24, vval = vv[vv["year"] == 2023], vv[vv["year"] == 2024], vv[vv["year"].isin(VAL)]
    decision, check = {}, {}
    g23 = fit(v23)
    for tier in vv["tier"].unique():
        a, b = v23[v23["tier"] == tier], v24[v24["tier"] == tier]
        n = a["race_id"].nunique(); w = n / (n + 1500)
        sc = w * fit(a).score(X(b)) + (1 - w) * g23.score(X(b))
        pb = race_softmax(sc, b["race_id"].to_numpy()); win = (b["fin"] == 1).to_numpy()
        llb = float(-np.log(np.clip(pb[win], 1e-4, 1)).mean()); llm = float(-np.log(np.clip(b["p_market"].to_numpy()[win], 1e-4, 1)).mean())
        decision[tier] = "混合" if llb < llm else "市場"; check[tier] = {"2024 混合": round(llb, 4), "2024 市場": round(llm, 4)}
    gv = fit(vval)
    ev["p_final"] = np.nan
    vv["p_final"] = np.nan
    for tier in vv["tier"].unique():
        msk = (vv["tier"] == tier).to_numpy()
        part = vv[msk]
        if decision[tier] == "市場":
            vv.loc[msk, "p_final"] = part["p_market"].to_numpy()
        else:
            a = vval[vval["tier"] == tier]; n = a["race_id"].nunique(); w = n / (n + 1500)
            vv.loc[msk, "p_final"] = race_softmax(w * fit(a).score(X(part)) + (1 - w) * gv.score(X(part)), part["race_id"].to_numpy())
    ev["p_final"] = vv["p_final"].to_numpy()
    info = {"score_temp": best_t, "stack_weights": [round(float(x), 3) for x in c2.w], "tier_decision": decision, "tier_check": check,
            "points_all": sm.points("全体")}
    return ev, info


def payout_map(pay, rid):
    p = pay[pay["race_id"] == rid]
    return {(r["bet_type"], str(r["combo"])): float(r["payout"]) for _, r in p.iterrows()}


def _key(bet, nums):
    if bet in ("umaren", "wide", "sanrenpuku"):
        return "-".join(str(x) for x in sorted(nums))
    if bet in ("umatan", "sanrentan"):
        return "->".join(str(x) for x in nums)
    return str(nums[0])


# JRA の実際の払戻の上限を大きく超える値は、元データの壊れ（数字の連結）として捨てる
CAP = {"tan": 100000, "fuku": 30000, "wide": 300000, "umaren": 1000000, "umatan": 2000000, "sanrenpuku": 5000000, "sanrentan": 40000000}


def _hit(bet, c, t):
    t1, t2, t3 = t
    if bet == "tan":
        return c[0] == t1
    if bet == "fuku":
        return c[0] in t
    if bet == "wide":
        return set(c) <= set(t)
    if bet == "umaren":
        return set(c) == {t1, t2}
    if bet == "umatan":
        return list(c) == [t1, t2]
    if bet == "sanrenpuku":
        return set(c) == set(t)
    if bet == "sanrentan":
        return list(c) == [t1, t2, t3]


def _plausible(bet, c, payout, q):
    """単勝オッズから求めた市場確率 q（馬番→確率）で、その組み合わせの理論配当を Harville で見積もり、
    実際の払戻が 1/20〜20倍の範囲に無ければ元データの壊れとみなす"""
    try:
        if bet == "tan":
            p = q[c[0]]
        elif bet == "fuku":
            a = c[0]; p = q[a] + sum(q[b] * q[a] / (1 - q[b]) for b in q if b != a) \
                + sum(q[b] * q[d] / (1 - q[b]) * q[a] / (1 - q[b] - q[d]) for b in q for d in q if len({a, b, d}) == 3)
        elif bet in ("umatan", "umaren", "wide", "sanrentan", "sanrenpuku"):
            def ordered(seq):
                pr, used = 1.0, 0.0
                for x in seq:
                    pr *= q[x] / max(1 - used, 1e-6); used += q[x]
                return pr
            if bet == "umatan":
                p = ordered(c)
            elif bet == "umaren":
                p = ordered(c) + ordered(c[::-1])
            elif bet == "sanrentan":
                p = ordered(c)
            elif bet == "sanrenpuku":
                p = sum(ordered(perm) for perm in itertools.permutations(c))
            else:   # wide: 2頭とも3着内
                p = sum(ordered(perm) for z in q if z not in c for perm in itertools.permutations(tuple(c) + (z,)))
        else:
            return True
        est = 100 * 0.78 / max(p, 1e-9)
        return est / 20 <= payout <= est * 20
    except Exception:
        return True


def bet_eval(ev, pay, pcol, ev_th=None, min_p=0.03, max_odds=50):
    """1レースずつ、印の順に買い目を作る。当たり外れは着順で判定し、払戻は払戻データから取る。
    当たったのに払戻が欠けている・壊れている場合は、そのレースのその買い方を集計から外す（0円扱いにしない）"""
    out = []
    pay = pay[pay["race_id"].isin(set(ev["race_id"]))]
    pay = pay[pay["payout"] <= pay["bet_type"].map(CAP).fillna(1e12)]
    pm_all = {rid: g for rid, g in pay.groupby("race_id")}
    for rid, g in ev.groupby("race_id"):
        g = g.sort_values(pcol, ascending=False)
        if g["um"].isna().any() or len(g) < 5 or rid not in pm_all:
            continue
        fin = g.dropna(subset=["fin"]).sort_values("fin")
        if (fin["fin"].head(3).tolist() != [1, 2, 3]):
            continue                                   # 同着・失格などで着順が単純でないレースは除く
        t = tuple(int(x) for x in fin["um"].head(3))
        pm = {(r.bet_type, str(r.combo)): float(r.payout) for r in pm_all[rid].itertuples()}
        q = dict(zip(g["um"].astype(int), (1 / g["odds"]) / (1 / g["odds"]).sum()))
        u = [int(x) for x in g["um"]]
        H, T, N, D1, D2 = u[:5]
        tickets = {
            "単勝◎": [("tan", (H,))], "複勝◎": [("fuku", (H,))], "ワイド◎-○": [("wide", (H, T))], "馬連◎-○": [("umaren", (H, T))],
            "馬単◎→○": [("umatan", (H, T))], "3連複◎○▲": [("sanrenpuku", (H, T, N))], "3連単◎→○→▲": [("sanrentan", (H, T, N))],
            "3連複◎-○▲△△(6点)": [("sanrenpuku", (H,) + c) for c in itertools.combinations([T, N, D1, D2], 2)],
            "ワイド◎-○▲(2点)": [("wide", (H, T)), ("wide", (H, N))],
            "的中率重視セット(22点)": [("tan", (H,)), ("fuku", (H,)), ("wide", (H, T)), ("wide", (H, N))] + [("umaren", (H, x)) for x in (T, N, D1, D2)]
            + [("umatan", (H, T)), ("umatan", (H, N))] + [("sanrenpuku", (H,) + c) for c in itertools.combinations([T, N, D1, D2], 2)]
            + [("sanrentan", (H, a, b)) for a in (T, N) for b in (T, N, D1, D2) if b != a],
        }
        if ev_th is not None:
            e = g[(g[pcol] * g["odds"] >= ev_th) & (g[pcol] >= min_p) & (g["odds"] <= max_odds)]
            tickets["単勝・期待値"] = [("tan", (int(x),)) for x in e["um"]]
        row = {"race_id": rid, "year": int(g["year"].iloc[0]), "tier": str(g["seg"].iloc[0]).split("・")[2]}
        for k, ts in tickets.items():
            cost, ret, bad = 100 * len(ts), 0.0, False
            for b, c in ts:
                if _hit(b, c, t):
                    v = pm.get((b, _key(b, c)))
                    if v is None or not _plausible(b, c, v, q):
                        bad = True; break
                    ret += v
            if bad:
                continue
            row[k + "|cost"] = cost; row[k + "|ret"] = ret; row[k + "|hit"] = int(ret > 0)
        out.append(row)
    return pd.DataFrame(out)


def summarize(b, label):
    keys = sorted({c.split("|")[0] for c in b.columns if "|" in c})
    rows = []
    for k in keys:
        c, r, h = b[k + "|cost"].fillna(0), b[k + "|ret"].fillna(0), b[k + "|hit"].fillna(0)
        n = int((c > 0).sum())
        if n == 0:
            continue
        roi = r.sum() / c.sum() * 100
        per = (r - c)[c > 0]
        eq = per.cumsum()
        rng = np.random.default_rng(1)
        rr, cc = r[c > 0].to_numpy(), c[c > 0].to_numpy()
        bs = [rr[i].sum() / cc[i].sum() * 100 for i in (rng.integers(0, n, n) for _ in range(300))]
        rows.append({"期間": label, "買い方": k, "レース数": n, "点数": int(c.sum() / 100), "的中率": round(float(h[c > 0].mean()), 4),
                     "回収率": round(float(roi), 1), "95%区間": f"{np.percentile(bs, 2.5):.0f}〜{np.percentile(bs, 97.5):.0f}",
                     "投資": int(c.sum()), "払戻": int(r.sum()), "最大ドローダウン": int((eq.cummax() - eq).max())})
    return rows


def prob_metrics(ev, pcol, label):
    rows = []
    for name, part in (("検証2023-24", ev[ev["year"].isin(VAL)]), ("テスト2025", ev[ev["year"] == 2025]), ("テスト2026", ev[ev["year"] == 2026]),
                       ("テスト2025-26", ev[ev["year"].isin(TEST)])):
        if not len(part):
            continue
        m = scorefit._metrics(part, part[pcol].to_numpy(), pcol)
        rows.append({"モデル": label, "期間": name, **{k: m[k] for k in ("races", "logloss", "honmei_win", "honmei_top3", "top3_hits", "spearman")}})
    return rows


def run(df):
    ev, info = build_predictions(df)
    pay = data.load_payouts()
    models = {"市場（単勝オッズ）": "p_market", "能力モデル（オッズなし）": "p_ability", "採点モデル（区分別配点）": "p_score_seg",
              "市場＋能力": "p_stack", "採用（段階別の3者混合）": "p_final"}
    pm = [r for lab, c in models.items() for r in prob_metrics(ev, c, lab)]
    # 単勝の期待値基準は検証期間で決める
    v = ev[ev["year"].isin(VAL)]
    best = None
    for th in (1.0, 1.05, 1.1, 1.2, 1.3, 1.5):
        b = bet_eval(v, pay, "p_final", ev_th=th)
        c, r = b["単勝・期待値|cost"].sum(), b["単勝・期待値|ret"].sum()
        n = int((b["単勝・期待値|cost"] > 0).sum())
        print(f"  検証 単勝期待値≥{th}: {n}R 回収率 {r / max(c, 1) * 100:.1f}%", flush=True)
        if n >= 150 and (best is None or r / c > best[1]):
            best = (th, r / c)
    th = best[0] if best else 1.1
    info["ev_threshold"] = th
    bets = []
    for lab, c in (("採用（段階別の3者混合）", "p_final"), ("市場（単勝オッズ）", "p_market"), ("採点モデル（区分別配点）", "p_score_seg")):
        b = bet_eval(ev, pay, c, ev_th=th if c == "p_final" else None)
        for name, part in (("検証2023-24", b[b["year"].isin(VAL)]), ("テスト2025", b[b["year"] == 2025]), ("テスト2026", b[b["year"] == 2026]),
                           ("テスト2025-26", b[b["year"].isin(TEST)])):
            for r in summarize(part, name):
                bets.append({"モデル": lab, **r})
        if c == "p_final":
            bt = b[b["year"].isin(TEST)]
            tier_rows = []
            for tier, part in bt.groupby("tier"):
                tier_rows += [{"段階": tier, **r} for r in summarize(part, "テスト2025-26") if r["買い方"] in ("単勝◎", "複勝◎", "ワイド◎-○", "3連複◎-○▲△△(6点)", "的中率重視セット(22点)")]
            info["tier_bets"] = tier_rows
    res = {"split": {"学習": f"2016〜{TRAIN_END}", "検証": "2023〜2024", "テスト": "2025〜2026（12/6まで）"}, "info": info,
           "prob": pm, "bets": bets}
    dump(res, OUT_DIR / "holdout.json", indent=1)
    return res
