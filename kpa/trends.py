# -*- coding: utf-8 -*-
"""6章・7章: 過去10年・20年・直近5年の傾向と全滅データ。

同名レース（毎年行われる重賞・特別）があればそれを主分析に、なければ『同じ場・芝ダ・距離・クラス帯』を使う。
全滅データは S/A/B/C の信頼度を付け、同じ原因から来る条件（例: 人気と前走人気）は重複して減点しないよう
『同じグループの中で最も信頼度の高いもの1つだけ』を減点に使う。
"""
import re
import numpy as np
import pandas as pd
from .config import TREND_SPAN, TREND_RECENT, TREND_SPAN_LONG

FACTORS = {
    "年齢": ("age_b", "馬"), "性別": ("sex_b", "馬"), "枠番": ("wk_b", "枠"), "馬番": ("um_b", "枠"),
    "人気": ("pop_b", "人気"), "単勝オッズ": ("odds_b", "人気"), "脚質": ("style_b", "脚質"), "斤量": ("kg_b", "馬"),
    "馬体重": ("bw_b", "馬"), "馬体重増減": ("bwc_b", "馬"), "前走着順": ("prev_fin_b", "前走"), "前走人気": ("prev_pop_b", "人気"),
    "前走着差": ("prev_mgn_b", "前走"), "前走距離": ("dist_chg_b", "前走"), "前走上がり順位": ("prev_agari_b", "前走"),
    "前走からの間隔": ("rest_b", "ローテ"), "年間出走数": ("runs_b", "ローテ"), "同コース実績": ("course_b", "適性"),
    "重賞実績": ("g_b", "格"), "前走の格": ("prev_cls_b", "格"), "騎手": ("jockey", "騎手"), "種牡馬": ("sire", "血統"),
}


ALIAS = [("ステークス", "S"), ("カップ", "C"), ("トロフィー", "T"), ("ハンデキャップ", "H"), ("ハンデ", "H"),
         ("ジュベナイルフィリーズ", "JF"), ("フューチュリティ", "FS"), ("アメリカジョッキークラブ", "AJC"), ("Ｓ", "S"), ("Ｃ", "C"), ("Ｔ", "T")]


def norm_name(s):
    s = re.sub(r"\(.*?\)|（.*?）", "", str(s))
    s = re.sub(r"^第\d+回", "", s).strip().replace(" ", "").replace("　", "")
    for a, b in ALIAS:
        s = s.replace(a, b)
    return s


def add_bins(d):
    d = d.copy()
    d["rname"] = d["race_name"].map(norm_name)
    d["age_b"] = d["age"].clip(upper=7).map(lambda a: f"{int(a)}歳" + ("以上" if a >= 7 else "") if pd.notna(a) else None)
    d["sex_b"] = d["sex"].astype(str).str[:1]
    d["wk_b"] = d["wk"].map(lambda x: f"{int(x)}枠" if pd.notna(x) else None)
    d["um_b"] = pd.cut(d["um"], [0, 4, 8, 12, 18], labels=["1-4番", "5-8番", "9-12番", "13-18番"])
    d["pop_b"] = pd.cut(d["popularity"], [0, 1, 2, 3, 5, 9, 99], labels=["1番人気", "2番人気", "3番人気", "4-5番人気", "6-9番人気", "10番人気以下"])
    d["odds_b"] = pd.cut(d["odds"], [0, 2.9, 4.9, 9.9, 19.9, 49.9, 9999], labels=["2.9倍以下", "3-4.9倍", "5-9.9倍", "10-19.9倍", "20-49.9倍", "50倍以上"])
    d["style_b"] = pd.cut(d["style_c1"], [-.01, .08, .25, .45, .7, 1.01], labels=["逃げ", "先行", "好位", "中団", "差し・追込"])
    d["kg_b"] = pd.cut(d["wt_carried"], [0, 54.5, 56.5, 57.5, 70], labels=["54kg以下", "55-56kg", "57kg", "58kg以上"])
    d["bw_b"] = pd.cut(d["body_weight"], [0, 439, 479, 519, 999], labels=["440kg未満", "440-479kg", "480-519kg", "520kg以上"])
    d["bwc_b"] = pd.cut(d["bw_change"], [-99, -10, -4, 3, 9, 99], labels=["-10kg以上減", "-4〜-9kg", "±3kg", "+4〜+9kg", "+10kg以上増"])
    d["prev_fin_b"] = pd.cut(d["fin_last"] * 17 + 1, [0, 1.5, 3.5, 5.5, 9.5, 99], labels=["前走1着", "前走2-3着", "前走4-5着", "前走6-9着", "前走10着以下"]) if "fin_last" in d else None
    d["prev_pop_b"] = pd.cut(d["prev_pop"], [0, 1, 3, 6, 99], labels=["前走1番人気", "前走2-3番人気", "前走4-6番人気", "前走7番人気以下"])
    d["prev_mgn_b"] = pd.cut(-d["prev_mgn"], [-9, 0.0, 0.3, 0.6, 1.0, 99], labels=["前走勝ち", "0.3秒以内", "0.4-0.6秒", "0.7-1.0秒", "1.1秒以上"])
    dd = d["dist_diff_prev"]
    d["dist_chg_b"] = np.select([dd >= 400, dd > 0, dd == 0, dd > -400, dd <= -400], ["400m以上延長", "延長", "同距離", "短縮", "400m以上短縮"], default=None)
    d["prev_agari_b"] = pd.cut(d["prev_agari_rank"], [-.01, .1, .3, .6, 1.01], labels=["上がり最上位級", "上がり上位", "上がり中位", "上がり下位"])
    d["rest_b"] = pd.cut(d["rest"], [0, 20, 35, 63, 119, 9999], labels=["中2週以内", "中3-4週", "中5-8週", "中9-16週", "中17週以上"])
    d["runs_b"] = pd.cut(d["runs_180"], [-1, 1, 3, 5, 99], labels=["半年1戦以下", "半年2-3戦", "半年4-5戦", "半年6戦以上"])
    d["course_b"] = np.where(d["course_n"] == 0, "同コース初", np.where(d["course_top3"] > 0, "同コース3着内あり", "同コース3着内なし"))
    d["g_b"] = np.where(d["cls_max_top3"] >= 3.3, "G1・G2で3着内あり", np.where(d["cls_max_top3"] >= 2.6, "G3で3着内あり", "重賞3着内なし"))
    d["prev_cls_b"] = np.select([d["cls_diff_prev"] < -0.3, d["cls_diff_prev"] > 0.3], ["前走が格上", "前走が格下"], default="前走が同格")
    return d


def history_for(d, race, span):
    """主分析の母集団：同名レース（あれば）→ なければ 同じ場・芝ダ・距離・クラス帯"""
    y = race["year"]
    base = d[d["fin"].notna() & (d["year"] < y) & (d["year"] >= y - span)]
    key = norm_name(race["race_name"])
    same = base[base["rname"] == key]
    if same["year"].nunique() < 5 and len(key) >= 3:      # 冠名つき（○○賞ステイヤーズS）と略称の違いを吸収
        same = base[base["rname"].str.endswith(key) | base["rname"].map(lambda x: len(x) >= 3 and key.endswith(x))]
        same = same[same["surface"] == race["surface"]]
    if same["year"].nunique() >= 5:
        return same, f"同名レース「{norm_name(race['race_name'])}」"
    c = base[(base["venue"] == race["venue"]) & (base["surface"] == race["surface"]) & (base["distance"] == race["distance"])
             & ((base["cls"] - race["cls"]).abs() <= 0.5)]
    return c, f"同条件（{race['venue']}{race['surface']}{int(race['distance'])}m・同クラス帯）"


def table(h, col):
    t = h.groupby(col, observed=True)["fin"].agg(頭数="size", 勝=lambda x: (x == 1).sum(), 連対=lambda x: (x <= 2).sum(), 複勝=lambda x: (x <= 3).sum())
    t["勝率"] = t["勝"] / t["頭数"]; t["連対率"] = t["連対"] / t["頭数"]; t["複勝率"] = t["複勝"] / t["頭数"]
    ret = h.assign(r=np.where(h["fin"] == 1, h["odds"], 0)).groupby(col, observed=True)["r"].mean()
    t["単勝回収率"] = ret
    return t


def reliability(n, hits, base):
    if hits > 0 or n == 0:
        return None, None
    p0 = (1 - base) ** n
    return ("S" if (p0 < 0.01 and n >= 30) else "A" if p0 < 0.05 else "B" if p0 < 0.2 else "C"), p0


def zenmetsu(h, min_n=8):
    rows = []
    bw = (h["fin"] == 1).mean(); b3 = (h["fin"] <= 3).mean()
    for label, (col, grp) in FACTORS.items():
        if col in ("jockey", "sire"):
            continue
        for val, t in table(h, col).iterrows():
            if t["頭数"] < min_n:
                continue
            for kind, hits, base in (("勝利なし", t["勝"], bw), ("3着内なし", t["複勝"], b3)):
                g, p0 = reliability(int(t["頭数"]), int(hits), base)
                if g:
                    rows.append({"条件": f"{label}: {val}", "col": col, "value": str(val), "group": grp, "種類": kind,
                                 "頭数": int(t["頭数"]), "成績": f'{int(t["勝"])}-{int(t["連対"] - t["勝"])}-{int(t["複勝"] - t["連対"])}-{int(t["頭数"] - t["複勝"])}',
                                 "勝率": t["勝率"], "連対率": t["連対率"], "複勝率": t["複勝率"], "偶然0の確率": round(p0, 3), "信頼度": g})
    return pd.DataFrame(rows)


def analyze(d, race, field):
    """1レース分の 6・7章。field はそのレースの出走馬（add_bins 済み）"""
    out = {}
    h10, label = history_for(d, race, TREND_SPAN)
    h20, _ = history_for(d, race, TREND_SPAN_LONG)
    h5, _ = history_for(d, race, TREND_RECENT)
    out["母集団"] = label
    out["期間"] = {k: (f"{int(x['year'].min())}〜{int(x['year'].max())}年・{x['race_id'].nunique()}レース・{len(x)}頭" if len(x) else "データなし")
                 for k, x in (("主分析(10年)", h10), ("補助(20年・データは2015年から)", h20), ("直近5年", h5))}
    tables = {}
    for label_f, (col, _) in FACTORS.items():
        if not len(h10):
            break
        t = table(h10, col)
        if col in ("jockey", "sire"):
            t = t[t["頭数"] >= 5].sort_values("複勝率", ascending=False).head(10)
        t5 = table(h5, col)[["頭数", "複勝率"]].rename(columns={"頭数": "5年頭数", "複勝率": "5年複勝率"}) if len(h5) else None
        if t5 is not None:
            t = t.join(t5, how="left")
        tables[label_f] = t.reset_index().rename(columns={col: "区分"}).to_dict("records")
    out["tables"] = tables
    # 重要傾向TOP15：全体の複勝率から最も離れた区分（サンプルで割り引く）
    base3 = (h10["fin"] <= 3).mean() if len(h10) else 0
    cand = []
    for label_f, recs in tables.items():
        for r in recs:
            n = r["頭数"]
            if n < 10 or label_f in ("騎手", "種牡馬"):
                continue
            se = np.sqrt(base3 * (1 - base3) / n)
            z = (r["複勝率"] - base3) / se if se > 0 else 0
            cand.append({"傾向": f"{label_f}: {r['区分']}", "成績": f"{r['勝']}-{r['連対']-r['勝']}-{r['複勝']-r['連対']}-{n-r['複勝']}",
                         "頭数": n, "勝率": r["勝率"], "複勝率": r["複勝率"], "z": z, "col": FACTORS[label_f][0], "value": str(r["区分"])})
    cand = sorted(cand, key=lambda x: -abs(x["z"]))[:15]
    for c in cand:
        c["信頼度"] = "高" if abs(c["z"]) >= 3 and c["頭数"] >= 30 else "中" if abs(c["z"]) >= 2 else "低"
        c["該当馬"] = field.loc[field[c["col"]].astype(str) == c["value"], "name"].tolist()
        c["方向"] = "好走" if c["z"] > 0 else "凡走"
    out["top15"] = cand
    z = zenmetsu(h10) if len(h10) else pd.DataFrame()
    zl = []
    if len(z):
        z20 = zenmetsu(h20) if len(h20) > len(h10) else pd.DataFrame()
        for _, r in z.sort_values(["信頼度", "偶然0の確率"]).iterrows():
            hit = field.loc[field[r["col"]].astype(str) == r["value"], "name"].tolist()
            also20 = bool(len(z20) and ((z20["条件"] == r["条件"]) & (z20["種類"] == r["種類"])).any())
            zl.append({**{k: r[k] for k in ("条件", "種類", "頭数", "成績", "勝率", "連対率", "複勝率", "偶然0の確率", "信頼度", "group")},
                       "長期でも全滅": also20, "該当馬": hit,
                       "例外の可能性": "あり（サンプルが少ない）" if r["信頼度"] in ("B", "C") else "低い（ただし市場は織り込み済み）"})
    out["zenmetsu"] = zl
    # 馬ごとの減点：同じグループは最も強いもの1つだけ（重複減点しない）
    pen = {}
    weight = {"S": 1.0, "A": 0.6, "B": 0.25, "C": 0.0}
    for name in field["name"]:
        hits = [x for x in zl if name in x["該当馬"]]
        by_g = {}
        for x in hits:
            w = weight[x["信頼度"]] * (1.0 if x["種類"] == "3着内なし" else 0.6)
            by_g[x["group"]] = max(by_g.get(x["group"], 0), w)
        pen[name] = {"penalty": round(sum(by_g.values()), 2), "conditions": [f'{x["条件"]}({x["種類"]}・{x["信頼度"]})' for x in hits]}
    out["penalty"] = pen
    return out
