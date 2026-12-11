# -*- coding: utf-8 -*-
"""18章: 配点の検証。過去レースで各項目の得点（0〜1）を作り、3着内に入るかどうかを
『初期配点の合計点』と『データで当てはめた配点の合計点』で比べる（学習=2023年、評価=2024〜2025年）。
当てはめた配点の方が評価期間で良ければ採用し、理由を out/score_weights.json に残す。"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from . import scoring, scenarios
from .config import SCORE_WEIGHTS, OUT_DIR
from .jsonio import dump


def _race_parts(g, E):
    race = g.iloc[0].to_dict()
    sb = pd.cut(g["style_c1"], [-.01, .2, .45, .7, 1.01], labels=["前", "好位", "中団", "後方"]).astype(str)
    eff = np.array([sum(p * E["pace_style"].get((c, s), 0) for c, p in zip("ABC", (0.3, 0.4, 0.3))) for s in sb])
    sc, _ = scoring.parts(g.reset_index(drop=True), race, eff, {})
    W = pd.Series(SCORE_WEIGHTS)
    return (sc[list(W.index)] / W).to_numpy(), (g["fin"].to_numpy() <= 3).astype(float)


def _ll(score, y, race):
    # 3着内かどうかをレース内の順位相当で評価：ロジスティック（切片はレースごとに頭数で調整）
    z = (score - score.mean()) / (score.std() + 1e-9)
    def f(ab):
        p = 1 / (1 + np.exp(-(ab[0] + ab[1] * z)))
        return -np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))
    r = minimize(f, [0, 1]); return r.fun


def validate(df, E, n_races=1500, seed=1):
    rng = np.random.default_rng(seed)
    d = df[df["fin"].notna() & df["year"].isin([2023, 2024, 2025])]
    ids = d["race_id"].unique()
    ids = rng.choice(ids, min(n_races * 2, len(ids)), replace=False)
    X, Y, R, YR = [], [], [], []
    for rid in ids:
        g = d[d["race_id"] == rid]
        if len(g) < 5:
            continue
        x, y = _race_parts(g, E)
        X.append(x); Y.append(y); R += [rid] * len(y); YR += [int(g["year"].iloc[0])] * len(y)
    X = np.vstack(X); Y = np.concatenate(Y); YR = np.array(YR)
    W0 = np.array(list(SCORE_WEIGHTS.values()), float)
    tr, te = YR == 2023, YR >= 2024
    # 非負の配点を当てはめ（合計100）
    held0 = [i for i, k in enumerate(SCORE_WEIGHTS) if k in ("調教・仕上がり", "過去統計への適合度")]
    def f(w):
        w = np.abs(w).copy(); w[held0] = 0; s = X[tr] @ w
        z = (s - s.mean()) / (s.std() + 1e-9)
        p = 1 / (1 + np.exp(-(-1.2 + 1.2 * z)))
        return -np.mean(Y[tr] * np.log(p + 1e-9) + (1 - Y[tr]) * np.log(1 - p + 1e-9))
    r = minimize(f, W0 / W0.sum(), method="Nelder-Mead", options={"maxiter": 3000})
    W1 = np.abs(r.x); W1 = W1 / W1.sum() * 100
    held = [i for i, k in enumerate(SCORE_WEIGHTS) if k in ("調教・仕上がり", "過去統計への適合度")]
    free = [i for i in range(len(W0)) if i not in held]
    W1[held] = W0[held]                       # データが無い・検証で作れない項目は初期配点のまま
    W1[free] = W1[free] / W1[free].sum() * (100 - W0[held].sum())
    Wb = (W0 + W1) / 2                        # 当てはめ過ぎを避けるため、初期配点との中間
    ll0 = _ll(X[te] @ W0, Y[te], None); ll1 = _ll(X[te] @ W1, Y[te], None); llb = _ll(X[te] @ Wb, Y[te], None)
    single = {k: round(float(np.corrcoef(X[te][:, i], Y[te])[0, 1]), 3) for i, k in enumerate(SCORE_WEIGHTS)}
    adopt = llb < ll0 - 0.001
    out = {"initial": SCORE_WEIGHTS, "fitted_raw": {k: round(float(w), 1) for k, w in zip(SCORE_WEIGHTS, W1)},
           "fitted": {k: round(float(w), 1) for k, w in zip(SCORE_WEIGHTS, Wb)},
           "eval_logloss_initial": round(float(ll0), 5), "eval_logloss_fitted_raw": round(float(ll1), 5), "eval_logloss_fitted": round(float(llb), 5),
           "corr_with_top3": single, "adopted": "fitted" if adopt else "initial",
           "reason": ("評価期間（2024〜2025年）で、初期配点と当てはめた配点の中間の方が3着内の予測が良かったため採用（当てはめ過ぎを避けて中間を使う）" if adopt else
                      "当てはめた配点の改善が小さいため初期配点のまま"), "races": int(len(set(R))),
           "note": "調教はデータが無いので配点を動かしていない。総合点は勝率ではない（勝率はモデルとシミュレーションで出す）"}
    dump(out, OUT_DIR / "score_weights.json", indent=1)
    return out
