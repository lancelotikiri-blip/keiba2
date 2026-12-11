# -*- coding: utf-8 -*-
"""18章: 全頭総合スコア（100点）。各項目はレース内の相対評価（0〜1）×配点。
取得できない項目（調教など）は 0 点にせず、0.5（中立）で埋め、レポートに『評価保留』と書く。
総合スコアは勝率ではない（勝率はモデルとシミュレーションから出す）。
"""
import numpy as np
import pandas as pd
from .config import SCORE_WEIGHTS


def _pct(s, higher_better=True):
    s = pd.Series(s, dtype=float)
    if s.notna().sum() <= 1 or s.nunique(dropna=True) <= 1:
        return pd.Series(0.5, index=s.index), True
    r = s.rank(pct=True, ascending=higher_better)
    return r.fillna(0.5), s.isna().all()


def current_weights():
    """out/score_weights.json で採用された配点（なければ初期配点）"""
    import json
    from .config import OUT_DIR
    p = OUT_DIR / "score_weights.json"
    if p.exists():
        j = json.loads(p.read_text(encoding="utf-8"))
        return j.get(j.get("adopted", "initial"), SCORE_WEIGHTS)
    return SCORE_WEIGHTS


def parts(field, race, scen_effect, zen_pen, weights=None):
    W = weights or current_weights()
    f = field
    heavy = bool(race.get("going_heavy", 0))
    short = bool(race.get("short_course", 0))
    P = {}
    P["基礎能力・対戦相手の質"] = (_pct(f["spd_rel_field"])[0] * 0.5 + _pct(f["spd_max5"])[0] * 0.3 + _pct(f["cls_max_top3"].fillna(-1))[0] * 0.2)
    apt = f["apt_short"] if short else f["apt_venue"].fillna(f["apt_short"])
    P["コース適性"] = (_pct(apt)[0] * 0.35 + _pct(f["apt_dist"])[0] * 0.3 + _pct(f["course_top3"].fillna(0.2))[0] * 0.2 + _pct(f["apt_slope"])[0] * 0.15)
    P["近走のレース内容"] = (_pct(f["spd_last"])[0] * 0.35 + _pct(f["mgn_mean5"])[0] * 0.25 + _pct(f["agari_rel5"])[0] * 0.25
                     + _pct(-f["fin_last"])[0] * 0.15 + 0.05 * f["trouble_prev"].fillna(0)).clip(0, 1)
    P["展開適性・位置取り"] = _pct(pd.Series(scen_effect, index=f.index))[0]
    P["調教・仕上がり"] = pd.Series(0.5, index=f.index)                 # データなし＝評価保留
    P["枠順・距離ロス"] = _pct(-(f["wk_rel"] - (0.3 if short else 0.5)).abs())[0]
    rest_ok = (f["rest"].between(21, 90)).astype(float) * 0.6 + (f["runs_180"] <= 4).astype(float) * 0.4 - 0.4 * f["rebound"].fillna(0)
    P["疲労・ローテーション"] = _pct(rest_ok)[0]
    P["騎手・厩舎"] = (_pct(f["jockey_course_top3"])[0] * 0.6 + _pct(f["trainer_top3"])[0] * 0.4)
    P["当日の馬場適性"] = _pct(f["apt_heavy"])[0] if heavy else _pct(f["apt_surface"])[0]
    P["過去統計への適合度"] = _pct(-pd.Series([zen_pen.get(n, {}).get("penalty", 0) for n in f["name"]], index=f.index))[0]
    sire = f[["sire_surf_top3", "sire_dist_top3"]].mean(axis=1)
    P["血統適性"] = _pct(sire)[0]
    total = sum(P[k] * W[k] for k in W)
    df = pd.DataFrame({k: (P[k] * W[k]).round(1) for k in W}, index=f.index)
    df["総合点"] = total.round(1)
    held = ["調教・仕上がり"] + (["血統適性"] if f["sire"].isna().all() else [])
    return df, held
