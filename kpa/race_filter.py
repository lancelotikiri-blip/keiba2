# -*- coding: utf-8 -*-
"""レースを絞ったときの検証。条件は検証期間（2023〜2024）だけで選び、テスト期間（2025〜2026）で確かめる。

1. 条件の候補（1つの切り口 × 区分、2つの切り口の組み合わせ）ごとに、検証期間の回収率を出す
2. 『検証期間でレース数が十分・回収率が基準以上・ブートストラップの下限も基準以上』の条件だけを選ぶ
3. 選んだ条件をテスト期間にそのまま当てはめる
何百もの条件を試すと偶然よく見える条件が必ず出るので、試した数と『検証で良かった条件がテストでどうなったか』を全部出す。
"""
import itertools
import numpy as np
import pandas as pd
from .holdout import VAL, TEST
from .jsonio import dump
from .config import OUT_DIR

BETS = ["単勝◎", "複勝◎", "ワイド◎-○", "馬連◎-○", "馬単◎→○", "3連複◎○▲", "3連複◎-○▲△△(6点)", "3連単◎→○→▲", "ワイド◎-○▲(2点)"]


def race_table(ev, pcol="p_final"):
    rows = []
    for rid, g in ev.groupby("race_id"):
        g = g.sort_values(pcol, ascending=False)
        h, s = g.iloc[0], g.iloc[1]
        ab_top = g.loc[g["p_ability"].idxmax(), "um"]; sc_top = g.loc[g["p_score_seg"].idxmax(), "um"]
        rows.append({"race_id": rid, "year": int(h["year"]), "段階": str(h["seg"]).split("・")[2], "芝ダ": str(h["seg"]).split("・")[0],
                     "距離": str(h["seg"]).split("・")[1], "頭数": int(len(g)), "場": h["venue"], "馬場": "道悪" if h["going_heavy"] else "良・稍",
                     "◎の推定勝率": float(h[pcol]), "2番手との差": float(h[pcol] - s[pcol]), "◎の単勝オッズ": float(h["odds"]),
                     "◎の人気": int(h["popularity"]) if pd.notna(h["popularity"]) else 99,
                     "◎の能力÷市場": float(h["p_ability"] / max(h["p_market"], 1e-4)),
                     "能力モデルも◎": bool(ab_top == h["um"]), "採点モデルも◎": bool(sc_top == h["um"]),
                     "◎の採点÷市場": float(h["p_score_seg"] / max(h["p_market"], 1e-4))})
    r = pd.DataFrame(rows)
    r["推定勝率帯"] = pd.cut(r["◎の推定勝率"], [0, .2, .3, .4, .5, 1], labels=["20%未満", "20-30%", "30-40%", "40-50%", "50%以上"]).astype(str)
    r["差の帯"] = pd.cut(r["2番手との差"], [-1, .05, .1, .2, 1], labels=["5%未満", "5-10%", "10-20%", "20%以上"]).astype(str)
    r["オッズ帯"] = pd.cut(r["◎の単勝オッズ"], [0, 1.9, 2.9, 4.9, 9.9, 999], labels=["1.9倍以下", "2-2.9倍", "3-4.9倍", "5-9.9倍", "10倍以上"]).astype(str)
    r["人気"] = np.where(r["◎の人気"] == 1, "◎=1番人気", "◎≠1番人気")
    r["頭数帯"] = pd.cut(r["頭数"], [0, 10, 14, 18], labels=["10頭以下", "11-14頭", "15頭以上"]).astype(str)
    r["能力の評価"] = pd.cut(r["◎の能力÷市場"], [0, .7, 1.0, 1.3, 99], labels=["能力<市場×0.7", "0.7-1.0", "1.0-1.3", "能力>市場×1.3"]).astype(str)
    r["3モデル一致"] = np.where(r["能力モデルも◎"] & r["採点モデルも◎"], "3モデル一致", "不一致あり")
    return r


DIMS = ["段階", "芝ダ", "距離", "頭数帯", "場", "馬場", "推定勝率帯", "差の帯", "オッズ帯", "人気", "能力の評価", "3モデル一致"]


def _roi(b, bet, idx):
    c = b.loc[idx, bet + "|cost"].dropna(); r = b.loc[c.index, bet + "|ret"]
    return (r.sum() / c.sum() * 100 if c.sum() else np.nan), len(c), (b.loc[c.index, bet + "|hit"].mean() if len(c) else np.nan), r.to_numpy(), c.to_numpy()


def _boot_lo(r, c, q=10, n=400, seed=1):
    if len(c) < 30:
        return np.nan
    rng = np.random.default_rng(seed)
    v = [r[i].sum() / c[i].sum() * 100 for i in (rng.integers(0, len(c), len(c)) for _ in range(n))]
    return float(np.percentile(v, q))


def search(rt, bets, min_races=150, roi_min=100.0):
    b = bets.set_index("race_id")
    rt = rt.set_index("race_id")
    rt = rt.loc[rt.index.intersection(b.index)]
    val = rt[rt["year"].isin(VAL)]; tst = rt[rt["year"].isin(TEST)]
    cells = []
    for d in DIMS:
        for v in rt[d].dropna().unique():
            cells.append(((d, v),))
    for d1, d2 in itertools.combinations(DIMS, 2):
        for v1 in rt[d1].dropna().unique():
            for v2 in rt[d2].dropna().unique():
                cells.append(((d1, v1), (d2, v2)))
    rows = []
    for cell in cells:
        mv = np.ones(len(val), bool); mt = np.ones(len(tst), bool)
        for d, v in cell:
            mv &= (val[d] == v).to_numpy(); mt &= (tst[d] == v).to_numpy()
        if mv.sum() < min_races:
            continue
        for bet in bets_list(bets):
            rv, nv, hv, r_, c_ = _roi(b, bet, val.index[mv])
            if nv < min_races:
                continue
            rt_, nt, ht, _, _ = _roi(b, bet, tst.index[mt])
            rows.append({"条件": " × ".join(f"{d}={v}" for d, v in cell), "買い方": bet, "検証レース": nv, "検証的中率": hv, "検証回収率": rv,
                         "検証下限(10%)": _boot_lo(r_, c_) if rv >= roi_min else np.nan,
                         "テストレース": nt, "テスト的中率": ht, "テスト回収率": rt_})
    return pd.DataFrame(rows)


def bets_list(bets):
    return [k for k in BETS if k + "|cost" in bets.columns]


def run():
    from .config import CACHE_DIR
    ev = pd.read_pickle(CACHE_DIR / "holdout_ev.pkl")
    bets = pd.read_pickle(CACHE_DIR / "holdout_bets_final.pkl")
    rt = race_table(ev)
    res = search(rt, bets)
    n_tested = len(res)
    sel = res[(res["検証回収率"] >= 100) & (res["検証下限(10%)"] >= 95)].sort_values("検証回収率", ascending=False)
    # 選んだ条件のテスト期間の合計（重複するレースも買い目ごとに数える）
    b = bets.set_index("race_id")
    out = {"試した条件×買い方の数": int(n_tested),
           "検証で回収率100%以上": int((res["検証回収率"] >= 100).sum()),
           "そのうちテストでも100%以上": int(((res["検証回収率"] >= 100) & (res["テスト回収率"] >= 100)).sum()),
           "選んだ条件（検証で回収率100%以上かつ下限95%以上）": sel.head(40).round(3).to_dict("records")}
    if len(sel):
        out["選んだ条件のテスト成績_平均"] = {"条件数": int(len(sel)), "テスト回収率の平均": round(float(sel["テスト回収率"].mean()), 1),
                                    "テスト回収率の中央値": round(float(sel["テスト回収率"].median()), 1),
                                    "テストで100%以上の割合": round(float((sel["テスト回収率"] >= 100).mean()), 3)}
    # 検証回収率の高さ別に、テストでどうなったか（平均への回帰の確認）
    res["検証回収率帯"] = pd.cut(res["検証回収率"], [0, 70, 80, 90, 100, 110, 130, 1000])
    reg = res.groupby("検証回収率帯", observed=True).agg(件数=("テスト回収率", "size"), 検証の平均=("検証回収率", "mean"), テストの平均=("テスト回収率", "mean"))
    out["検証で良かった条件ほどテストで良いか"] = reg.round(1).reset_index().astype({"検証回収率帯": str}).to_dict("records")
    # 単独の切り口（全部）
    single = res[~res["条件"].str.contains(" × ")]
    out["単独の切り口_全部"] = single.round(3).to_dict("records")
    dump(out, OUT_DIR / "race_filter.json", indent=1)
    return out, res, rt
