# -*- coding: utf-8 -*-
"""競馬最終のデータを1つの表にまとめる（1行＝1頭×1レース）。

  過去: ml_dataset.csv.gz（2015〜2025）＋ ledger/new_ml_rows.csv（2026年の確定レース）
  付加: ledger/horse_agari.csv（馬ごとの上がり3F・通過順）, ledger/race_extra.csv（2026年の天候・馬場）,
        ledger/horse_pedigree.csv（父・母父）
  未来: ledger/pending_entries.csv（出走予定）, ledger/odds_log/*.csv.gz（時系列オッズ）
  払戻: payouts.csv.gz ＋ ledger/payouts_new.csv
"""
import glob
import numpy as np
import pandas as pd
from .config import SOURCE_DIR, CACHE_DIR, VENUES
PEDIGREE_FROM = 2025

BASE_COLS = ["race_id", "date", "venue", "surface", "distance", "course_ring", "course_dir", "going", "weather",
             "grade", "race_name", "field_size", "horse_key", "name", "um", "wk", "sex", "age", "wt_carried",
             "body_weight", "bw_change", "jockey", "trainer", "odds", "popularity", "finish_pos", "time_sec",
             "time_diff_win", "pos_pct_c1", "pos_pct_c4", "is_jump", "fillies_only", "wt_type_handicap",
             "wt_type_betsujo", "wt_type_teiryo", "wt_type_barei", "age_min", "age_up", "prize_1", "post_time",
             "pace_diff", "first_3f", "last_3f_laps", "race_no", "blinker", "class_text"]


def _fix_prize(df):
    """class_text の『本賞金:590,240,…万円』から1着賞金（円）を取り直す"""
    if "class_text" in df.columns:
        m = df["class_text"].astype(str).str.extract(r"本賞金[:：]\s*([\d.]+)")[0]
        v = pd.to_numeric(m, errors="coerce") * 10000
        df["prize_1"] = v.where(v.notna(), df.get("prize_1"))
    return df


def _src(rel):
    for p in (SOURCE_DIR / rel, SOURCE_DIR / "data" / rel):
        if p.exists():
            return p
    return None


def _read(rel, **kw):
    p = _src(rel)
    return pd.read_csv(p, low_memory=False, **kw) if p else pd.DataFrame()


def _corners_to_pct(corners, field):
    """'4-4-5-3' と頭数から 最初のコーナー・最後のコーナーの位置（0=先頭,1=最後方）"""
    def f(s, n):
        try:
            v = [int(x) for x in str(s).replace("(", "").replace(")", "").split("-") if x.strip().isdigit()]
            if not v or not n or n <= 1:
                return (np.nan, np.nan)
            return ((v[0] - 1) / (n - 1), (v[-1] - 1) / (n - 1))
        except Exception:
            return (np.nan, np.nan)
    r = [f(c, n) for c, n in zip(corners, field)]
    return np.array([x[0] for x in r]), np.array([x[1] for x in r])


def class_level(prize, grade, race_name=""):
    """1着本賞金(万円)からクラスの格を連続値で（新馬・未勝利≈0, 1勝≈0.7, 2勝≈1.2, 3勝≈1.9, OP≈2.2, G3≈3, G2≈3.6, G1≈4.5）"""
    p = pd.to_numeric(prize, errors="coerce")
    p = p.where((p > 1e5) & (p < 2e9))           # 円。壊れた値（賞金がつながった数字）は捨てる
    lv = np.log2(p.clip(lower=3e6) / 5.5e6)
    g = grade.astype(str)
    lv = np.where(g.str.fullmatch("GI"), np.maximum(lv, 4.2), lv)
    lv = np.where(g.str.fullmatch("GII"), np.maximum(lv, 3.4), lv)
    lv = np.where(g.str.fullmatch("GIII"), np.maximum(lv, 2.8), lv)
    return pd.Series(lv, index=prize.index).fillna(1.0)


def load_history(use_cache=True):
    cache = CACHE_DIR / "history.pkl"
    if use_cache and cache.exists():
        return pd.read_pickle(cache)
    h = _read("ml_dataset.csv.gz", usecols=lambda c: c in BASE_COLS)
    n = _read("ledger/new_ml_rows.csv").rename(columns={"finish_rank": "finish_pos"})
    if len(n):
        n = _fix_prize(n)
        ex = _read("ledger/race_extra.csv")
        if len(ex):
            n = n.merge(ex[["race_id", "um", "weather", "going", "course_dir", "course_ring"]], on=["race_id", "um"], how="left")
        h = pd.concat([h, n[[c for c in BASE_COLS if c in n.columns]]], ignore_index=True)
    h["race_id"] = h["race_id"].astype(str)
    h = h.drop_duplicates(["race_id", "um"], keep="last")
    ag = _read("ledger/horse_agari.csv")
    if len(ag):
        ag["race_id"] = ag["race_id"].astype(str)
        h = h.merge(ag.rename(columns={"agari": "agari_h"}), on=["race_id", "um"], how="left")
        c1, c4 = _corners_to_pct(h["corners"], h["field_size"])
        h["pos_pct_c1"] = h["pos_pct_c1"].fillna(pd.Series(c1, index=h.index))
        h["pos_pct_c4"] = h["pos_pct_c4"].fillna(pd.Series(c4, index=h.index))
        h = h.drop(columns=["corners"])
    ped = _read("ledger/horse_pedigree.csv")
    if len(ped):
        h = h.merge(ped[["horse_key", "sire", "damsire"]].drop_duplicates("horse_key"), on="horse_key", how="left")
        # 血統は『その後も走り続けた馬』から順に取得されているため、取得済みかどうか自体が未来の情報になる。
        # 全馬の血統がそろう 2025年以降のレースだけで使う（それ以前は欠損扱い）
        early = pd.to_datetime(h["date"]).dt.year < PEDIGREE_FROM
        h.loc[early, ["sire", "damsire"]] = np.nan
    h = normalize(h)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h.to_pickle(cache)
    return h


def normalize(h):
    h = h.copy()
    for c in BASE_COLS + ["sire", "damsire", "agari_h"]:
        if c not in h.columns:
            h[c] = np.nan
    h["date"] = pd.to_datetime(h["date"])
    h["year"] = h["date"].dt.year
    h["fin"] = pd.to_numeric(h["finish_pos"], errors="coerce")
    h["is_jump"] = h["is_jump"].fillna(False).astype(bool) | h["surface"].astype(str).str.contains("障")
    h["surface"] = h["surface"].astype(str).str.replace("ダート", "ダ").str[:1]
    h["venue"] = h["venue"].fillna(h["race_id"].str[4:6].map(VENUES))
    h["venue_k"] = np.where(h["course_ring"].astype(str).str.startswith("内") & h["venue"].isin(["阪神", "京都"]),
                            h["venue"] + "内", h["venue"])
    h["cls"] = class_level(h["prize_1"], h["grade"], h["race_name"])
    h["going_heavy"] = h["going"].isin(["重", "不良"]).astype(float)
    h["field_size"] = h.groupby("race_id")["um"].transform("count").where(h["field_size"].isna(), h["field_size"])
    for c in ("odds", "popularity", "wt_carried", "body_weight", "bw_change", "age", "wk", "um", "distance", "time_sec", "time_diff_win"):
        h[c] = pd.to_numeric(h[c], errors="coerce")
    h["mkt"] = (1 / h["odds"]).where(h["odds"] > 0)
    h["mkt"] = h["mkt"] / h.groupby("race_id")["mkt"].transform("sum")
    return h


def load_upcoming():
    """出走予定（着順なし）。競馬最終が毎日 20:00 に更新する pending_entries と、最新オッズ"""
    p = _read("ledger/pending_entries.csv")
    if not len(p):
        return p
    p["race_id"] = p["race_id"].astype(str)
    p = p.rename(columns={"finish_rank": "finish_pos"})
    p["finish_pos"] = np.nan
    p = _fix_prize(p)
    ped = _read("ledger/horse_pedigree.csv")
    if len(ped):
        p = p.merge(ped[["horse_key", "sire", "damsire"]].drop_duplicates("horse_key"), on="horse_key", how="left")
    od = latest_odds(p["race_id"].unique())
    if len(od):
        t = od[od["bet_type"] == "tan"][["race_id", "combo", "odds"]].rename(columns={"odds": "odds_live"})
        t["um"] = pd.to_numeric(t["combo"], errors="coerce")
        p = p.merge(t[["race_id", "um", "odds_live"]], on=["race_id", "um"], how="left")
        p["odds"] = p["odds_live"].fillna(p["odds"])
    import os
    if os.environ.get("LIVE_ODDS") == "1":         # 当日朝のタスク：今日のレースだけ最新の単勝オッズを取りに行く
        from . import live_odds
        today = pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d")
        ids = sorted(p.loc[p["date"].astype(str).str[:10] == today, "race_id"].unique())
        lv = live_odds.fetch(ids) if ids else pd.DataFrame()
        if len(lv):
            p = p.merge(lv, on=["race_id", "um"], how="left")
            p["odds"] = p["odds_live"].fillna(p["odds"])
            p["popularity"] = p["pop_live"].fillna(p["popularity"])
    return normalize(p[[c for c in BASE_COLS + ["sire", "damsire"] if c in p.columns]])


def latest_odds(race_ids=None):
    """odds_log から各レース・券種・組番の最新オッズ（とその時刻）"""
    files = sorted(glob.glob(str(SOURCE_DIR / "ledger" / "odds_log" / "*.csv.gz")))[-3:]
    if not files:
        return pd.DataFrame()
    o = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    o["race_id"] = o["race_id"].astype(str)
    if race_ids is not None:
        o = o[o["race_id"].isin(set(map(str, race_ids)))]
    o = o.sort_values("ts")
    return o.groupby(["race_id", "bet_type", "combo"], as_index=False).last()


def odds_history(race_id):
    """17章: そのレースの時系列オッズ"""
    files = sorted(glob.glob(str(SOURCE_DIR / "ledger" / "odds_log" / "*.csv.gz")))[-3:]
    if not files:
        return pd.DataFrame()
    o = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    o["race_id"] = o["race_id"].astype(str)
    return o[o["race_id"] == str(race_id)].sort_values("ts")


def load_payouts():
    a = _read("payouts.csv.gz")
    b = _read("ledger/payouts_new.csv")
    p = pd.concat([a, b], ignore_index=True)
    if len(p):
        p["race_id"] = p["race_id"].astype(str)
        p = p.drop_duplicates(["race_id", "bet_type", "combo"], keep="last")
    return p
