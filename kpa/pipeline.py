# -*- coding: utf-8 -*-
"""1レースの全工程（5〜24章）をまとめて実行し、レポート用の辞書を返す。"""
import datetime as dt
import numpy as np
import pandas as pd
from . import trends, scenarios, scoring, betting, daycond
from .config import SCORE_WEIGHTS, N_SIM, SEED, COND_IN_PROB

JST = dt.timezone(dt.timedelta(hours=9))


def stage_of(field, race, now=None):
    """5章: 情報の確定段階"""
    now = now or dt.datetime.now(JST)
    d = pd.Timestamp(race["date"]).date()
    has_wk = field["wk"].notna().all()
    has_odds = field["odds"].notna().all()
    has_bw = field["body_weight"].notna().all() and (field["body_weight"] > 0).all()
    if not has_wk:
        return 1, "第1段階：出走馬確定前（暫定）"
    if now.date() < d - dt.timedelta(days=1) or not has_odds:
        return 2, "第2段階：出走馬・枠順確定後"
    if now.date() == d - dt.timedelta(days=1) or not has_bw:
        return 3, "第3段階：レース前日"
    return 4, "第4段階：レース当日"


def horse_notes(h, sc, z, scen, sens, pts=None):
    """6章: 長所・短所・好走条件・凡走条件"""
    w = pd.Series(pts or SCORE_WEIGHTS)
    cats = sc.drop(labels=["総合点"])[w.index]
    rel = (cats / w.replace(0, np.nan)).astype(float).fillna(0.5)
    good = [k for k in rel.sort_values(ascending=False).index[:3] if rel[k] >= 0.6 and k != "調教・仕上がり"]
    bad = [k for k in rel.sort_values().index[:3] if rel[k] <= 0.4 and k != "調教・仕上がり"]
    up = [k for k, t in sens["table"].items() if k != "基準" and t[h["name"]]["順位"] < sens["table"]["基準"][h["name"]]["順位"] - 1]
    down = [k for k, t in sens["table"].items() if k != "基準" and t[h["name"]]["順位"] > sens["table"]["基準"][h["name"]]["順位"] + 1]
    facts = []
    if pd.notna(h.get("spd_max5")):
        facts.append(f"近5走のスピード指数 最高{h['spd_max5']:+.2f}・平均{h['spd_mean5']:+.2f}（相手関係込み {h['spd_rel_field']:+.2f}）")
    if pd.notna(h.get("course_n")) and h["course_n"] > 0:
        facts.append(f"同コース{int(h['course_n'])}走（3着内率 {h['course_top3']:.0%}）")
    if pd.notna(h.get("rest")):
        facts.append(f"前走から{int(h['rest'])}日・半年で{int(h['runs_180'])}走")
    if h.get("rebound"):
        facts.append("前走G1・G2で3着内からの間隔が短い（反動に注意）")
    if h.get("trouble_prev"):
        facts.append("前走は4角の位置より大きく着順を落とした（不利・失速の可能性）")
    if h.get("first_time_surface"):
        facts.append("この芝・ダートは初めて")
    if h.get("jockey_change"):
        facts.append("乗り替わり")
    zc = z.get(h["name"], {}).get("conditions", [])
    return {"長所": good, "短所": bad, "好走条件": up, "凡走条件": down, "事実": facts, "全滅データ": zc}


def audit(res):
    """24章: 独立監査（ルールで点検し、問題があれば指摘して修正内容を書く）"""
    a = []
    sim = res["simulation"]["check"]
    a.append(("確率は整合しているか", f"勝率合計 {sim['win_sum']:.1%}・連対率合計 {sim['top2_sum']:.0%}・3着内率合計 {sim['top3_sum']:.0%}",
              abs(sim["win_sum"] - 1) < 0.01 and abs(sim["top3_sum"] - 3) < 0.03))
    hs = pd.DataFrame(res["horses"])
    top = hs.sort_values("勝率", ascending=False).iloc[0]
    if pd.notna(top.get("市場勝率")):
        r = top["勝率"] / max(top["市場勝率"], 1e-4)
        a.append(("本命を過大評価していないか", f"◎の推定勝率 {top['勝率']:.1%} ／ 市場 {top['市場勝率']:.1%}（比 {r:.2f}）", 0.7 <= r <= 1.4))
        same = top["人気"] == 1
        a.append(("人気馬に引きずられていないか", "◎が1番人気と同じ。採用モデルは市場とほぼ同じ精度で、能力モデル単独は市場より劣る（検証結果）" if same else "◎は1番人気と別の馬", True))
    a.append(("穴馬を無理に探していないか", "☆は『オッズ10倍以上・推定勝率3%以上・期待値0.9以上』の馬だけに付ける。該当なしなら付けない", True))
    z = res["trends"]["zenmetsu"]
    weak = [x for x in z if x["信頼度"] in ("B", "C")]
    a.append(("全滅データのサンプル数は十分か", f"全滅{len(z)}件のうち B・C（少数・偶然の可能性）{len(weak)}件。減点に使うのは S・A だけ（B は弱く、C は使わない）", True))
    a.append(("過去データに依存しすぎていないか", "全滅データは過去の重賞で検証すると、当てはまる馬の弱さはオッズにほぼ織り込み済み（実際÷市場 0.94）。減点は小さくしている", True))
    a.append(("同じ要素を重複評価していないか", "全滅データは同じ原因のグループ（人気・前走・枠など）ごとに1つだけ減点。スコアの各項目は別の列から作る", True))
    a.append(("調教時計に依存しすぎていないか", "調教データは取得できないため使っていない（評価保留）", True))
    a.append(("血統イメージに依存していないか", "血統は配点3点。種牡馬の過去の芝ダ・距離帯成績だけを使い、実績より優先しない", True))
    n_tr = ((res.get("day_cond") or {}).get("条件", {}).get("傾向") or {}).get("レース数", 0)
    a.append(("馬場バイアスの根拠は十分か", (f"当日の同じ芝・ダートの結果は{n_tr}レース分。{'3レース未満なので参考程度。' if n_tr < 3 else ''}シナリオの確率を小さく動かすだけで、勝率は動かしていない" if n_tr
              else "当日の結果がまだ無いため、内外の偏りは過去の平均的な発生率で扱っている（断定しない）"), True))
    a.append(("オッズ分析が後付けになっていないか", "市場ありモデルの混合比は、評価する年より前のデータだけで決めている（ウォークフォワード）", True))
    miss = res["status"]["未取得"]
    a.append(("取得していない情報を使っていないか", "未取得: " + "、".join(miss), True))
    bh = res["horses_detail"].get(top["馬名"], {})
    a.append(("本命が負ける最も合理的な理由", "、".join(bh.get("凡走条件", [])[:3] + bh.get("短所", [])[:2]) or "大きな弱点は見当たらない（それでも勝率は" + f"{top['勝率']:.0%}）", True))
    hole = [h for h in res["horses"] if res["marks"].get(h["馬名"]) in ("☆", "注")]
    if hole:
        hh = res["horses_detail"].get(hole[0]["馬名"], {})
        a.append(("穴馬が好走する合理的な根拠", f"{hole[0]['馬名']}: " + ("、".join(hh.get("長所", []) + hh.get("好走条件", [])[:2]) or "展開の後押しが必要"), True))
    return [{"項目": x, "結果": y, "問題なし": ok} for x, y, ok in a]


def run_race(field, race, hist_bins, E, engine_pred, odds_map, odds_hist=None, now=None, budget=None, n_sim=N_SIM, score=None, live=None):
    field = field.reset_index(drop=True).copy()
    names = field["name"].tolist()
    p_market = field["mkt"].to_numpy() if field["mkt"].notna().all() else None
    p_ab = engine_pred["p_ability"].to_numpy()
    if "p_final" in engine_pred and engine_pred["p_final"].notna().all():
        p_use = engine_pred["p_final"].to_numpy(); prob_label = engine_pred.attrs.get("label", "混合")
    elif engine_pred["p_stack"].notna().all():
        p_use = engine_pred["p_stack"].to_numpy(); prob_label = "市場＋能力のスタッキング"
    else:
        p_use = p_ab; prob_label = "能力モデル（オッズ未発表）"
    p_use = p_use / p_use.sum()
    live = live or {}
    cond, coef = live.get("cond"), daycond.load_coef()
    p_cond, cond_parts = daycond.adjust(field, p_use, cond, coef) if cond and coef else (None, {})
    if p_cond is not None and COND_IN_PROB:
        p_use = p_cond; prob_label += "＋当日の条件"
    if cond and coef:
        E = dict(E, base_rates=daycond.tilt(E["base_rates"], cond["傾向"], coef))
    p_score = engine_pred["p_score"].to_numpy() if "p_score" in engine_pred else None
    stg, stg_label = stage_of(field, race, now)
    if live.get("final"):
        stg, stg_label = 5, "第5段階：発走5分前のオッズで更新（最終）"
    # 6・7章
    fb = trends.add_bins(field)
    tr = trends.analyze(hist_bins, race, fb)
    # 21章 シミュレーション
    order, pace, bias, sp = scenarios.simulate(p_use, field, race, E, n=n_sim)
    summ, pos, chk = scenarios.summarize(order, names)
    per = scenarios.per_scenario(order, pace, bias, names)
    pmap = scenarios.position_map(field)
    # 展開適性 = シナリオ別勝率の加重平均と全体の差（展開の向き不向き）
    scen_eff = np.zeros(len(names))
    for c, v in per.items():
        if c in "ABC":
            d = {x["name"]: x["p1"] for x in v["top5"]}
            scen_eff += np.array([d.get(n, 0) for n in names]) * v["share"]
    sens = scenarios.sensitivity(p_use, p_ab, field, race, E, tr["penalty"], n=min(30000, n_sim))
    # 18章（データで決めた区分別の配点。なければ初期配点）
    sm, fd = score if score else (None, None)
    if sm is not None and fd is not None:
        from .scorefit import score_points_table, NO_DATA
        sc, pts, seg_used = score_points_table(sm, fd.reset_index(drop=True))
        zp = pd.Series([tr["penalty"].get(n, {}).get("penalty", 0) for n in names])
        sc["過去統計への適合度"] = ((1 - zp.rank(pct=True)) * 4.0).round(1) if zp.nunique() > 1 else 2.0
        sc["総合点"] = sc.drop(columns=["総合点"]).sum(axis=1).round(1)
        held = list(NO_DATA)
    else:
        sc, held = scoring.parts(field, race, scen_eff, tr["penalty"])
        pts, seg_used = dict(SCORE_WEIGHTS), "初期配点"
    # 23章
    r = summ.copy()
    r["odds"] = field["odds"].to_numpy(); r["p_ability"] = p_ab; r["p_market"] = p_market if p_market is not None else np.nan
    r["ev"] = np.where(r["odds"].notna(), r["p1"] * r["odds"], np.nan)
    r["riser"] = [n in sens["conditional_risers"] for n in names]
    marks = betting.make_marks(r)
    cls = betting.classify(r)
    sets = betting.build_sets(order, field, {k: v for k, v in marks.items() if v != "消"}, odds_map, budget if budget is not None else 3000)
    combos = betting.combo_tables(order, field, odds_map)
    horses = []
    for i, h in field.iterrows():
        rr = r.iloc[i]
        horses.append({"馬番": None if pd.isna(h["um"]) else int(h["um"]), "枠": None if pd.isna(h["wk"]) else int(h["wk"]), "馬名": h["name"],
                       "騎手": h["jockey"], "斤量": h["wt_carried"], "性齢": f"{str(h['sex'])[:1]}{'' if pd.isna(h['age']) else int(h['age'])}",
                       "脚質": scenarios.style_of(h["style_c1"], h["style_c4"]), "父": h.get("sire"),
                       "総合点": float(sc.loc[i, "総合点"]), "能力評価": float(sc.loc[i, "基礎能力・対戦相手の質"]), "コース適性": float(sc.loc[i, "コース適性"]),
                       "当日条件込み勝率（参考）": None if p_cond is None else round(float(p_cond[i]), 4),
                       "当日条件の効き": {g: round(float(v[i]), 3) for g, v in cond_parts.items()}, "調教評価": "評価保留", "展開評価": float(sc.loc[i, "展開適性・位置取り"]), "採点モデル勝率": None if p_score is None else round(float(p_score[i]), 4),
                       "勝率": round(float(rr["p1"]), 4), "連対率": round(float(rr["p2"]), 4), "複勝率": round(float(rr["p3"]), 4),
                       "5着内率": round(float(rr["p5"]), 4), "平均着順": round(float(rr["mean_rank"]), 2), "最頻着順": int(rr["mode_rank"]),
                       "着順分布": rr["dist"], "適正単勝オッズ": round(1 / rr["p1"], 1) if rr["p1"] > 0 else None,
                       "実際の単勝オッズ": None if pd.isna(h["odds"]) else float(h["odds"]), "人気": None if pd.isna(h["popularity"]) else int(h["popularity"]),
                       "期待値": None if pd.isna(rr["ev"]) else round(float(rr["ev"]), 2), "能力モデル勝率": round(float(p_ab[i]), 4),
                       "市場勝率": None if p_market is None else round(float(p_market[i]), 4), "分類": cls[h["name"]],
                       "信頼度": "高" if sens["top3_stability"][h["name"]] >= 0.8 else "中" if sens["top3_stability"][h["name"]] >= 0.4 else "低",
                       "得点内訳": {k: float(sc.loc[i, k]) for k in pts}, "着順": None if pd.isna(h["fin"]) else int(h["fin"])})
    detail = {h["name"]: horse_notes(h, sc.loc[i], tr["penalty"], per, sens, pts) for i, h in field.iterrows()}
    hs = pd.DataFrame(horses)
    def top5(col, asc=False):
        return hs.sort_values(col, ascending=asc).head(5)[["馬名", col]].to_dict("records")
    rank = {"⑦ 調教・仕上がりTOP5": "調教データが取得できないため評価保留",
            "⑧ コース適性TOP5": top5("コース適性"), "⑨ 展開が向く馬TOP5": top5("展開評価"),
            "⑩ 潜在能力TOP5": top5("能力評価"), "⑪ 3着以内の信頼度TOP5": top5("複勝率"),
            "⑫ 激走穴馬TOP5": hs[(hs["人気"].fillna(99) >= 6)].assign(穴=lambda x: x["複勝率"] - x["市場勝率"].fillna(0) * 2.2).sort_values("穴", ascending=False).head(5)[["馬名", "複勝率", "人気"]].to_dict("records"),
            "⑬ 危険な人気馬": hs[(hs["人気"].fillna(99) <= 3) & (hs["能力モデル勝率"] < hs["市場勝率"].fillna(0) * 0.75)][["馬名", "人気", "能力モデル勝率", "市場勝率"]].to_dict("records")}
    best = hs.sort_values("勝率", ascending=False)
    order_pred = best["馬名"].head(5).tolist()
    tri = combos["3連単TOP10"]
    conf_val = float(best["勝率"].iloc[0])
    gap = conf_val - float(best["勝率"].iloc[1]) if len(best) > 1 else conf_val
    conf = "A" if conf_val >= 0.35 and gap >= 0.12 else "B" if conf_val >= 0.22 else "C" if conf_val >= 0.14 else "D"
    no_edge = not any((t.get("期待値") or 0) >= EV_OK for s in sets.values() for t in s["tickets"])
    res = {
        "race": {k: (None if pd.isna(v) else (v.isoformat() if hasattr(v, "isoformat") else v)) for k, v in race.items()
                 if k in ("race_id", "date", "venue", "surface", "distance", "race_name", "grade", "field_size", "post_time", "going", "weather", "race_no", "cls")},
        "status": {"段階": stg_label, "分析日時": dt.datetime.now(JST).strftime("%Y-%m-%d %H:%M JST"),
                   "確定": [x for x, ok in (("出走馬", True), ("枠順・馬番", field["wk"].notna().all()), ("単勝オッズ", field["odds"].notna().all()),
                                            ("馬体重", field["body_weight"].fillna(0).gt(0).all()), ("馬場状態", pd.notna(race.get("going")))) if ok],
                   "未確定": [x for x, ok in (("枠順・馬番", field["wk"].notna().all()), ("単勝オッズ（発売中は変動）", field["odds"].notna().all() and stg < 4),
                                             ("馬体重", field["body_weight"].fillna(0).gt(0).all())) if not ok],
                   "未取得": ["調教・追い切り"] + daycond.missing(cond or {}, race.get("surface")) + ["パドック・返し馬", "大口投票", "関係者コメント"]
                   + ([] if odds_map else ["券種別オッズ"])},
        "trends": tr, "horses": horses, "horses_detail": detail, "marks": marks, "rankings": rank,
        "scenarios": {"pace": {c: {"名前": scenarios.PACES[c], "確率": round(v, 3)} for c, v in sp["pace_p"].items()},
                      "overlay": {c: {"名前": scenarios.OVERLAYS[c], "確率": round(v, 3)} for c, v in sp["overlay_p"].items()},
                      "前に行く馬の数": sp["n_front"], "シナリオ別上位5頭": per, "位置取り": {**pmap, "馬名": names}},
        "simulation": {"回数": int(order.shape[0]), "乱数シード": SEED, "check": chk,
                       "モデル": f"勝率＝{prob_label}。Plackett-Luce に共通のペース・馬場・枠の偏りを加えて着順を生成",
                       "前提": "各馬の勝率はモデル値に合わせて補正。2着以下は温度0.8で選ぶ（過去の3着内率に合わせた値）。ペース・脚質・枠の効果は2016年以降の確定レースから推定"},
        "sensitivity": sens, "bets": sets, "combos": combos,
        "prediction": {"着順": order_pred, "次点": tri[1]["馬名"] if len(tri) > 1 else None, "最有力3連単": tri[0] if tri else None},
        "confidence": {"レベル": conf, "根拠": f"◎の推定勝率 {conf_val:.0%}、2番手との差 {gap:.0%}。採用モデルの精度は市場とほぼ同等"},
        "skip": no_edge,
        "odds_history": odds_hist or {},
        "day_cond": {"説明": daycond.describe(cond, race.get("surface"), coef), "条件": cond, "勝率に反映": COND_IN_PROB} if cond else None,
        "score_held": held, "score_points": pts, "score_segment": seg_used, "prob_model": prob_label,
    }
    res["audit"] = audit(res)
    return res


EV_OK = 1.0
