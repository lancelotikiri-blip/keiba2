# -*- coding: utf-8 -*-
"""15章 展開シナリオ・21章 モンテカルロ・22章 感度分析。

効果の大きさは仮定で決めず、過去レースから推定する：
  「あるペース（または馬場・枠の偏り）のレースで、ある脚質の馬が、市場の予想よりどれだけ多く勝ったか」
  効果 = log（実際の勝ち数 ÷ 市場の予想勝ち数）。少ない区分は 0 に寄せる。
シミュレーションは Plackett-Luce（Gumbel ノイズ）で、各回ごとに『ペース・馬場の偏り』を1つ引き、
同じレースの馬に共通に効かせる（＝馬同士の相関）。勝率の合計は必ず 100%、3着内率は 300% になる。
"""
import numpy as np
import pandas as pd
from .config import N_SIM, SEED, PLACE_TAU

STYLES = ["逃げ", "先行", "好位", "中団", "差し", "追込"]
PACES = {"A": "スローの瞬発力勝負", "B": "平均ペースの総合力勝負", "C": "ハイペースの持久力勝負"}
OVERLAYS = {"D": "早仕掛けのロングスパート", "E": "逃げ馬が楽に先行する前残り", "F": "先行争いで差し馬が浮上",
            "G": "内枠有利・距離ロスの少ない馬", "H": "内が荒れて外差し有利"}


def style_of(c1, c4):
    if pd.isna(c1):
        return "不明"
    if c1 >= 0.45 and pd.notna(c4) and c4 < c1 - 0.25:
        return "まくり"
    return STYLES[int(np.digitize(c1, [0.06, 0.2, 0.38, 0.58, 0.8]))]


def _style_bucket(c1):
    return pd.cut(c1, [-.01, .2, .45, .7, 1.01], labels=["前", "好位", "中団", "後方"])


def learn_effects(df):
    """過去レースからペース・脚質・枠の効果を推定（確定レースのみ）"""
    d = df[df["fin"].notna() & df["mkt"].notna() & df["style_c1"].notna() & (df["year"] >= 2016)].copy()
    r = d.groupby("race_id").agg(pace=("pace_diff", "first"), surface=("surface", "first"), dist=("distance", "first"),
                                 heavy=("going_heavy", "first"))
    r["db"] = (r["dist"] // 400)
    r["pq"] = r.groupby(["surface", "db"])["pace"].rank(pct=True)
    # pace_diff = 前半3F − 後半3F。小さい（前半が速い）ほどハイペース
    r["pace_cls"] = np.where(r["pq"] <= 1 / 3, "C", np.where(r["pq"] >= 2 / 3, "A", "B"))
    d = d.join(r[["pace_cls"]], on="race_id")
    d["sb"] = _style_bucket(d["style_c1"]).astype(str)
    d["wkb"] = np.where(d["wk_rel"] <= 0.375, "内", np.where(d["wk_rel"] >= 0.75, "外", "中"))
    d["win"] = (d["fin"] == 1).astype(float)

    def eff(keys, k0=40):
        t = d.groupby(keys, observed=True).agg(w=("win", "sum"), e=("mkt", "sum"))
        return ((t["w"] + k0 * 0.1) / (t["e"] + k0 * 0.1)).pipe(np.log).to_dict()

    E = {"pace_style": eff(["pace_cls", "sb"]), "heavy_style": eff(["going_heavy", "sb"]),
         "heavy_wk": eff(["going_heavy", "wkb"])}
    # 前に行く馬の数とペースの関係（15章: 前に行く馬が多いとハイペースになりやすいか）
    d["front"] = (d["style_c1"] <= 0.15).astype(int)
    nf = d.groupby("race_id")["front"].sum().clip(upper=4)
    r = r.join(nf.rename("nf"))
    E["pace_by_nfront"] = r.groupby("nf")["pace_cls"].value_counts(normalize=True).unstack().fillna(0).to_dict("index")
    # 前残り・差し・内外（勝ち馬の位置と枠）
    w = d[d["fin"] == 1]
    E["base_rates"] = {"E": float((w["pos_pct_c4"] <= 0.15).mean()), "F": float((w["pos_pct_c4"] >= 0.5).mean()),
                       "D": float(((w["pos_pct_c1"] - w["pos_pct_c4"]) >= 0.3).mean()),
                       "G": float((w["wk_rel"] <= 0.375).mean()), "H": float(((w["wk_rel"] >= 0.75) & (w["pos_pct_c4"] >= 0.4)).mean())}
    return E


def scenario_probs(field, race, E):
    nf = int(min((field["style_c1"] <= 0.15).sum(), 4))
    pp = E["pace_by_nfront"].get(nf) or E["pace_by_nfront"].get(float(nf)) or {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}
    p = {k: float(pp.get(k, 0)) for k in "ABC"}
    s = sum(p.values()) or 1
    p = {k: v / s for k, v in p.items()}
    br = E["base_rates"]
    heavy = bool(race.get("going_heavy", 0))
    ov = {"D": br["D"], "E": br["E"] * (1.3 if nf <= 1 else 0.8 if nf >= 3 else 1.0),
          "F": br["F"] * (1.25 if nf >= 3 else 0.85 if nf <= 1 else 1.0),
          "G": br["G"] * (0.85 if heavy else 1.05), "H": br["H"] * (1.4 if heavy else 1.0)}
    return p, ov, nf


def simulate(p_win, field, race, E, n=N_SIM, seed=SEED, force=None, strength_adj=None):
    """各馬の勝率 p_win を保ったまま、共通のペース・馬場の偏りで相関を付けて着順を n 回引く"""
    rng = np.random.default_rng(seed)
    k = len(p_win)
    pace_p, ov, nf = scenario_probs(field, race, E)
    sb = _style_bucket(field["style_c1"]).astype(str).to_numpy()
    wkb = np.where(field["wk_rel"].to_numpy() <= 0.375, "内", np.where(field["wk_rel"].to_numpy() >= 0.75, "外", "中"))
    eff_pace = np.array([[E["pace_style"].get((c, s), 0.0) for s in sb] for c in "ABC"])
    hv = 1.0 if force and force.get("heavy") is not None and force["heavy"] else float(race.get("going_heavy", 0))
    if force and force.get("heavy") is False:
        hv = 0.0
    eff_heavy = np.array([E["heavy_style"].get((1.0, s), 0) - E["heavy_style"].get((0.0, s), 0) + E["heavy_wk"].get((1.0, w), 0) - E["heavy_wk"].get((0.0, w), 0)
                          for s, w in zip(sb, wkb)])
    apt_h = np.nan_to_num(field["apt_heavy"].to_numpy(float), nan=0.0).clip(-1.5, 1.5) * 0.25
    wk_in = np.where(wkb == "内", 1.0, np.where(wkb == "外", -1.0, 0.0))
    back = np.where(np.isin(sb, ["中団", "後方"]), 1.0, -0.5)
    base = np.log(np.clip(p_win, 1e-5, 1))
    if strength_adj is not None:
        base = base + strength_adj
    # シナリオを引く
    if force and force.get("pace"):
        pace = np.full(n, "ABC".index(force["pace"]))
    else:
        pace = rng.choice(3, n, p=[pace_p[c] for c in "ABC"])
    bias = rng.choice(3, n, p=[ov["G"], ov["H"], max(1 - ov["G"] - ov["H"], 0)])   # 0=内有利,1=外差し,2=なし
    if force and force.get("bias"):
        bias = np.full(n, {"G": 0, "H": 1}[force["bias"]])
    heavy_draw = rng.random(n) < (hv if hv in (0.0, 1.0) else 0.0)
    shared = eff_pace[pace] + np.where(heavy_draw[:, None], eff_heavy + apt_h, 0.0) \
        + np.where(bias[:, None] == 0, 0.12 * wk_in, 0.0) + np.where(bias[:, None] == 1, 0.12 * (-wk_in) * back, 0.0)
    # 勝率が p_win に合うよう、共通効果の平均を差し引いて基準を補正（反復）
    s = base.copy()
    for _ in range(3):
        g = rng.gumbel(size=(20000, k))
        idx = rng.integers(0, n, 20000)
        w = np.bincount(np.argmax(s + shared[idx] + g, 1), minlength=k) / 20000
        s = s + 0.8 * (np.log(np.clip(p_win, 1e-5, 1)) + (0 if strength_adj is None else strength_adj) - np.log(np.clip(w, 1e-5, 1)))
    # 1着は勝率どおり、2着以下は温度 PLACE_TAU で平らにして選ぶ（Harville の人気馬3着内率の過大評価を補正）
    strength = s + shared
    win = np.argmax(strength + rng.gumbel(size=(n, k)), axis=1)
    rest = PLACE_TAU * strength + rng.gumbel(size=(n, k))
    rest[np.arange(n), win] = np.inf
    order = np.argsort(-rest, axis=1)
    return order, pace, bias, {"pace_p": pace_p, "overlay_p": ov, "n_front": nf}


def summarize(order, names):
    n, k = order.shape
    pos = np.empty_like(order); pos[np.arange(n)[:, None], order] = np.arange(k)[None, :]
    r = pd.DataFrame({"name": names})
    for i in (1, 2, 3, 5):
        r[f"p{i}"] = (pos < i).mean(0)
    r["p_2nd"] = (pos == 1).mean(0); r["p_3rd"] = (pos == 2).mean(0)
    r["mean_rank"] = pos.mean(0) + 1
    r["mode_rank"] = [int(np.bincount(pos[:, j]).argmax()) + 1 for j in range(k)]
    r["dist"] = [np.bincount(pos[:, j], minlength=k)[:min(k, 18)].tolist() for j in range(k)]
    chk = {"win_sum": round(float(r["p1"].sum()), 4), "top2_sum": round(float(r["p2"].sum()), 4), "top3_sum": round(float(r["p3"].sum()), 4)}
    return r, pos, chk


def per_scenario(order, pace, bias, names):
    out = {}
    for c, lab in PACES.items():
        m = pace == "ABC".index(c)
        if m.sum() < 500:
            continue
        r, _, _ = summarize(order[m], names)
        out[c] = {"name": lab, "share": round(float(m.mean()), 3), "top5": r.sort_values("p1", ascending=False).head(5)[["name", "p1", "p3"]].round(3).to_dict("records")}
    for code, b in (("G", 0), ("H", 1)):
        m = bias == b
        if m.sum() < 500:
            continue
        r, _, _ = summarize(order[m], names)
        out[code] = {"name": OVERLAYS[code], "share": round(float(m.mean()), 3), "top5": r.sort_values("p1", ascending=False).head(5)[["name", "p1", "p3"]].round(3).to_dict("records")}
    return out


def position_map(field):
    """15章: スタート〜ゴールの想定位置（頭数中の順位）"""
    k = len(field)
    c1 = field["style_c1"].fillna(0.5).to_numpy(); c4 = field["style_c4"].fillna(pd.Series(c1, index=field.index)).to_numpy()
    stages = {"スタート直後": c1 * 0.9, "1コーナー": c1, "向正面": (2 * c1 + c4) / 3, "3コーナー": (c1 + 2 * c4) / 3, "4コーナー": c4, "直線入口": c4}
    res = {}
    for st, v in stages.items():
        res[st] = (pd.Series(v).rank(method="first").astype(int)).tolist()
    return res


def sensitivity(p_stack, p_ability, field, race, E, zen_pen, n=30000):
    """22章: 条件を変えたときの順位の変化。上位を保つ馬＝軸候補"""
    names = field["name"].tolist()
    variants = {
        "基準": {}, "スローペース": {"force": {"pace": "A"}}, "ハイペース": {"force": {"pace": "C"}},
        "良馬場": {"force": {"heavy": False}}, "道悪": {"force": {"heavy": True}},
        "内枠有利": {"force": {"bias": "G"}}, "外差し有利": {"force": {"bias": "H"}},
    }
    top = int(np.argmax(p_stack))
    longshots = np.argsort(p_stack)[: max(1, len(names) // 3)]
    adj_fav = np.zeros(len(names)); adj_fav[top] = -0.4
    adj_long = np.zeros(len(names)); adj_long[longshots] = 0.4
    front = field["style_c1"].fillna(0.5).to_numpy() <= 0.1
    adj_start = np.where(front, -0.5, 0.0)
    pen = np.array([-0.35 * zen_pen.get(nm, {}).get("penalty", 0) for nm in names])
    variants.update({"本命の能力低下": {"adj": adj_fav}, "穴馬の上振れ": {"adj": adj_long}, "逃げ馬の出遅れ": {"adj": adj_start},
                     "市場オッズを使わない": {"p": p_ability}, "全滅データで減点": {"adj": pen}})
    rows = {}
    for name, v in variants.items():
        p = v.get("p", p_stack)
        order, *_ = simulate(p, field, race, E, n=n, force=v.get("force"), strength_adj=v.get("adj"))
        r, _, _ = summarize(order, names)
        r["rank"] = r["p3"].rank(ascending=False, method="first").astype(int)
        rows[name] = r.set_index("name")[["p1", "p3", "rank"]]
    stay = {nm: sum(1 for t in rows.values() if t.loc[nm, "rank"] <= 3) / len(rows) for nm in names}
    cond = {nm: [k for k, t in rows.items() if t.loc[nm, "rank"] <= 3 and rows["基準"].loc[nm, "rank"] > 3] for nm in names}
    table = {k: {nm: {"勝率": round(float(t.loc[nm, "p1"]), 3), "複勝率": round(float(t.loc[nm, "p3"]), 3), "順位": int(t.loc[nm, "rank"])} for nm in names}
             for k, t in rows.items()}
    return {"table": table, "top3_stability": stay, "conditional_risers": {k: v for k, v in cond.items() if v},
            "note": "調教評価・馬体重の変化はデータが無いため感度分析の対象外（評価保留）"}
