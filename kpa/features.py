# -*- coding: utf-8 -*-
"""特徴量（プロンプト 8〜14・16章）。すべて『そのレースの発走前に分かっていた情報』だけで作る。

1レースの結果から作る値（run_*）は、その馬の『次のレース以降』でしか使わない（shift してから集計）。
騎手・調教師・種牡馬の成績は『前日まで』の累積。コースの基準タイムは『前年まで』の値。
"""
import numpy as np
import pandas as pd
from .config import SHORT_STRAIGHT, SLOPE, RIGHT_HAND

ABILITY_FEATURES = [  # 能力モデル（オッズ・人気を使わない）
    "spd_last", "spd_mean5", "spd_max5", "spd_rel_field", "field_q", "mgn_mean5", "fin_mean5", "fin_last",
    "agari_rank5", "agari_rel5", "style_c1", "style_c4", "gain_mean5", "n_runs", "rest", "runs_180",
    "cls", "cls_diff_prev", "cls_max_top3", "dist", "dist_diff_prev", "apt_surface", "apt_dist", "apt_venue",
    "apt_short", "apt_slope", "apt_dir", "apt_heavy", "course_n", "course_top3", "jockey_top3", "jockey_win",
    "jockey_course_top3", "trainer_top3", "trainer_win", "sire_surf_top3", "sire_dist_top3", "wk_rel", "um",
    "field_size", "wt_carried", "wt_diff", "age", "sex_f", "sex_g", "body_weight", "bw_change", "is_jump",
    "going_heavy", "short_course", "handicap", "rebound", "trouble_prev", "first_time_surface", "jockey_change",
]
MARKET_FEATURES = ["log_mkt", "popularity"]


def _prior_rate(df, keys, target, n0=30):
    """keys ごとの target の『前日まで』の平均（ベイズ縮小：全体平均に n0 頭分寄せる）"""
    k = df[keys + ["date"]].copy()
    k["y"] = df[target].astype(float)
    k["c"] = df[target].notna().astype(float)
    k["y"] = k["y"].fillna(0)
    day = k.groupby(keys + ["date"], sort=True)[["y", "c"]].sum().reset_index().sort_values(keys + ["date"])
    g = day.groupby(keys, sort=False)
    day["cy"] = g["y"].cumsum() - day["y"]
    day["cc"] = g["c"].cumsum() - day["c"]
    prior = df[target].mean()
    day["rate"] = (day["cy"] + n0 * prior) / (day["cc"] + n0)
    return k[keys + ["date"]].merge(day[keys + ["date", "rate", "cc"]], on=keys + ["date"], how="left")["rate"].to_numpy()


def _horse_prior_mean(df, keys, col):
    """馬ごと（＋条件ごと）の、それまでのレースの平均（そのレース自身は含めない）"""
    g = df.groupby(keys, sort=False)[col]
    s = g.cumsum() - df[col].fillna(0)
    c = g.cumcount()
    v = df[col].notna().astype(float)
    cnt = v.groupby([df[k] for k in keys]).cumsum() - v
    return (s / cnt.replace(0, np.nan)).to_numpy(), cnt.to_numpy()


def course_par(df):
    """コース（場・芝ダ・距離・馬場の重さ）ごとの基準タイムと標準偏差。年ごとに『前年まで』の値を使う"""
    d = df[df["fin"].notna() & df["time_sec"].notna() & (df["fin"] <= df["field_size"])].copy()
    d["gg"] = np.where(d["going"].isin(["重", "不良"]), "H", np.where(d["going"] == "稍重", "S", "G"))
    key = ["venue", "surface", "distance", "gg"]
    agg = d.groupby(key + ["year"])["time_sec"].agg(["sum", "count"]).reset_index()
    agg["sq"] = d.groupby(key + ["year"])["time_sec"].apply(lambda x: (x ** 2).sum()).to_numpy()
    agg = agg.sort_values(key + ["year"])
    g = agg.groupby(key)
    for c in ("sum", "count", "sq"):
        agg["c_" + c] = g[c].cumsum() - agg[c]
    agg["par"] = agg["c_sum"] / agg["c_count"]
    agg["sd"] = np.sqrt(np.maximum(agg["c_sq"] / agg["c_count"] - agg["par"] ** 2, 0.04))
    # 前年までのデータがない年（最初の年）は同じ年の値で代用
    first = agg["c_count"] < 30
    agg.loc[first, "par"] = agg.loc[first, "sum"] / agg.loc[first, "count"]
    agg.loc[first, "sd"] = 1.0
    return agg[key + ["year", "par", "sd"]], key


def build(hist, upcoming=None):
    """hist（確定レース）と upcoming（出走予定・着順なし）をまとめて特徴量を作る"""
    df = hist if upcoming is None or not len(upcoming) else pd.concat([hist, upcoming], ignore_index=True)
    df = df.drop_duplicates(["race_id", "um"], keep="last").sort_values(["date", "race_id", "um"]).reset_index(drop=True)
    # --- そのレース自身の走り（次走以降でだけ使う） ---
    par, key = course_par(df)
    df["gg"] = np.where(df["going"].isin(["重", "不良"]), "H", np.where(df["going"] == "稍重", "S", "G"))
    df = df.merge(par, on=key + ["year"], how="left")
    done = df["fin"].notna()
    df["run_spd"] = np.where(done, np.clip(-(df["time_sec"] - df["par"]) / df["sd"], -4, 4), np.nan)
    df["run_mgn"] = np.where(done, -np.clip(df["time_diff_win"], -1, 4), np.nan)
    fs = df["field_size"].clip(lower=2)
    df["run_fin"] = np.where(done, (df["fin"] - 1) / (fs - 1), np.nan)
    ar = df.groupby("race_id")["agari_h"].rank(method="average")
    df["run_agari_rank"] = np.where(done, (ar - 1) / (fs - 1), np.nan)
    df["run_agari_rel"] = np.where(done, df.groupby("race_id")["agari_h"].transform("median") - df["agari_h"], np.nan)
    df["run_gain"] = np.where(done, df["pos_pct_c4"] - df["run_fin"], np.nan)
    df["run_top3"] = np.where(done, (df["fin"] <= 3).astype(float), np.nan)
    df["run_win"] = np.where(done, (df["fin"] == 1).astype(float), np.nan)
    # 年による賞金水準の変化をならしたクラス
    df["cls"] = df["cls"] - (df.groupby("year")["cls"].transform("median") - 0.45)
    df["short_course"] = df["venue_k"].isin(SHORT_STRAIGHT).astype(float)
    df["slope"] = df["venue"].isin(SLOPE).astype(float)
    df["right"] = df["venue"].isin(RIGHT_HAND).astype(float)
    df["dist"] = df["distance"]
    df["dband"] = (df["distance"] // 400).astype("Int64")

    # --- 馬ごとの近走（直前5走） ---
    df = df.sort_values(["horse_key", "date"]).reset_index(drop=True)
    gh = df.groupby("horse_key", sort=False)
    prev = gh[["run_spd", "run_mgn", "run_fin", "run_agari_rank", "run_agari_rel", "run_gain", "pos_pct_c1",
               "pos_pct_c4", "cls", "distance", "date", "surface", "jockey", "fin", "grade", "popularity"]].shift()
    roll = prev[["run_spd", "run_mgn", "run_fin", "run_agari_rank", "run_agari_rel", "run_gain", "pos_pct_c1", "pos_pct_c4"]] \
        .groupby(df["horse_key"]).rolling(5, min_periods=1)
    m5 = roll.mean().reset_index(level=0, drop=True).sort_index()
    df["spd_last"] = prev["run_spd"]
    df["spd_mean5"] = m5["run_spd"]
    df["spd_max5"] = prev["run_spd"].groupby(df["horse_key"]).rolling(5, min_periods=1).max().reset_index(level=0, drop=True).sort_index()
    df["mgn_mean5"] = m5["run_mgn"]
    df["fin_mean5"] = m5["run_fin"]
    df["fin_last"] = prev["run_fin"]
    df["agari_rank5"] = m5["run_agari_rank"]
    df["agari_rel5"] = m5["run_agari_rel"]
    df["gain_mean5"] = m5["run_gain"]
    df["style_c1"] = m5["pos_pct_c1"]
    df["style_c4"] = m5["pos_pct_c4"]
    df["n_runs"] = gh.cumcount()
    df["rest"] = (df["date"] - prev["date"]).dt.days
    # 半年の出走数
    t = df["date"].astype("int64") // 86_400_000_000_000
    cnt = np.zeros(len(df))
    hk = df["horse_key"].to_numpy(); tv = t.to_numpy()
    start = 0
    for i in range(len(df)):
        if i == 0 or hk[i] != hk[i - 1]:
            start = i
        j = start
        while tv[i] - tv[j] > 180:
            j += 1
        start = j
        cnt[i] = i - j
    df["runs_180"] = cnt
    df["cls_diff_prev"] = df["cls"] - prev["cls"]
    df["prev_pop"] = prev["popularity"]
    df["prev_mgn"] = prev["run_mgn"]
    df["prev_agari_rank"] = prev["run_agari_rank"]
    df["dist_diff_prev"] = df["distance"] - prev["distance"]
    df["first_time_surface"] = (~df["surface"].isin([])).astype(float)
    top3cls = df["cls"].where(df["fin"] <= 3)
    df["cls_max_top3"] = top3cls.groupby(df["horse_key"]).transform(lambda s: s.shift().cummax())
    df["jockey_change"] = (prev["jockey"].notna() & (prev["jockey"] != df["jockey"])).astype(float)
    df["rebound"] = ((prev["grade"].astype(str).isin(["GI", "GII"])) & (prev["fin"] <= 3) & (df["rest"] < 35)).astype(float)
    df["trouble_prev"] = (prev["run_gain"] < -0.35).astype(float)   # 前走、4角の位置より大きく着順を落とした

    # --- 条件別の適性（その馬のそれまでの平均スピード指数） ---
    for name, keys in (("apt_surface", ["horse_key", "surface"]), ("apt_dist", ["horse_key", "dband"]),
                       ("apt_venue", ["horse_key", "venue"]), ("apt_short", ["horse_key", "short_course"]),
                       ("apt_slope", ["horse_key", "slope"]), ("apt_dir", ["horse_key", "right"]),
                       ("apt_heavy", ["horse_key", "going_heavy"])):
        v, c = _horse_prior_mean(df, keys, "run_spd")
        df[name] = v - df["spd_mean5"]           # 普段より上か下か
        if name == "apt_surface":
            df["first_time_surface"] = ((c == 0) & (df["n_runs"] > 0)).astype(float)
    v, c = _horse_prior_mean(df, ["horse_key", "venue", "surface", "distance"], "run_top3")
    df["course_top3"] = v; df["course_n"] = c

    # --- 騎手・調教師・種牡馬（前日までの累積） ---
    df = df.sort_values(["date", "race_id", "um"]).reset_index(drop=True)
    df["jockey_top3"] = _prior_rate(df, ["jockey"], "run_top3")
    df["jockey_win"] = _prior_rate(df, ["jockey"], "run_win")
    df["jockey_course_top3"] = _prior_rate(df, ["jockey", "venue", "surface"], "run_top3")
    df["trainer_top3"] = _prior_rate(df, ["trainer"], "run_top3")
    df["trainer_win"] = _prior_rate(df, ["trainer"], "run_win")
    df["sire_surf_top3"] = np.where(df["sire"].notna(), _prior_rate(df.assign(sire=df["sire"].fillna("_")), ["sire", "surface"], "run_top3", 50), np.nan)
    df["sire_dist_top3"] = np.where(df["sire"].notna(), _prior_rate(df.assign(sire=df["sire"].fillna("_")), ["sire", "dband"], "run_top3", 50), np.nan)

    # --- 相手の強さ（10章）・枠・斤量 ---
    df["field_q"] = df.groupby("race_id")["spd_mean5"].transform("mean")
    df["spd_rel_field"] = df["spd_mean5"] - df["field_q"]
    mx = df.groupby("race_id")["wk"].transform("max").clip(lower=1)
    df["wk_rel"] = df["wk"] / mx
    df["wt_diff"] = df["wt_carried"] - df.groupby("race_id")["wt_carried"].transform("mean")
    df["sex_f"] = df["sex"].astype(str).str.startswith("牝").astype(float)
    df["sex_g"] = df["sex"].astype(str).str.startswith("セ").astype(float)
    df["handicap"] = df["wt_type_handicap"].fillna(0).astype(float)
    df["is_jump"] = df["is_jump"].astype(float)
    df["log_mkt"] = np.log(df["mkt"].clip(lower=1e-4))
    return df
