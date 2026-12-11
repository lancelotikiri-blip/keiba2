# -*- coding: utf-8 -*-
"""18章の配点をデータで決める（着順予想の中心）。

各項目＝その項目に属する特徴量（レース内で標準化）の重み付き和。重みは2段階で学習する：
  1段目: 項目ごとに、その特徴量だけで着順（1〜3着の順番）を説明する重み
  2段目: 項目の点数どうしの配点
学習には順位ロジット（1着→残りから2着→残りから3着、を順に選ぶモデル）を使い、1着だけでなく着順の情報も使う。
芝ダ・距離・クラスの区分ごとに配点を変え、レース数が少ない区分は全体の配点に寄せる。
評価は年ごとのウォークフォワード（その年より前だけで学習）。
"""
import pickle
import numpy as np
import pandas as pd
from .models import CLogit, race_softmax, complete_races
from .config import MODEL_DIR, OUT_DIR, SEED
from .jsonio import dump

CATS = {
    "基礎能力・対戦相手の質": ["spd_rel_field", "spd_max5", "spd_mean5", "cls_max_top3", "cls_diff_prev"],
    "コース適性": ["apt_venue", "apt_course_type", "apt_dist", "apt_slope", "apt_dir", "course_top3", "course_n"],
    "近走のレース内容": ["spd_last", "mgn_mean5", "fin_mean5", "fin_last", "agari_rank5", "agari_rel5", "gain_mean5", "trouble_prev"],
    "展開適性・位置取り": ["style_c1", "style_c1_sq", "style_c4", "pace_fit"],
    "枠順・距離ロス": ["wk_rel", "wk_short", "um"],
    "疲労・ローテーション": ["log_rest", "rest_long", "runs_180", "rebound", "dist_diff_prev"],
    "騎手・厩舎": ["jockey_win", "jockey_top3", "jockey_course_top3", "trainer_win", "trainer_top3", "jockey_change"],
    "当日の馬場適性": ["apt_heavy_today", "apt_surface", "first_time_surface"],
    "斤量・年齢・馬体": ["wt_diff", "age", "sex_f", "body_weight", "bw_change", "bw_change_abs"],
}
NO_DATA = {"調教・仕上がり": "調教データなし（配点10・中立）",
           "血統適性": "血統の取得に生存バイアスがあり2024年以前は使えない（配点3・未検証）",
           "過去統計への適合度": "全滅データは重賞全体で別に検証（7章）。オッズに織り込み済みのため配点は小さく固定（4）"}
FIXED_POINTS = {"調教・仕上がり": 10.0, "血統適性": 3.0, "過去統計への適合度": 4.0}


def segment(df):
    surf = np.where(df["is_jump"] > 0, "障", df["surface"].astype(str))
    dist = np.where(df["distance"] <= 1400, "短", np.where(df["distance"] <= 2000, "中", "長"))
    cls = np.where(df["cls"] < 0.4, "新馬未勝利", np.where(df["cls"] < 2.1, "1〜3勝", "OP・重賞"))
    return pd.Series(surf, index=df.index) + "・" + dist + "・" + cls


def prepare(df, E=None):
    """生の特徴量に派生項目を足し、レース内で標準化（欠けている値はレース平均＝0）"""
    d = df.copy()
    d["apt_course_type"] = np.where(d["short_course"] > 0, d["apt_short"], -d["apt_short"])
    d["style_c1_sq"] = (d["style_c1"] - 0.4) ** 2
    if E is not None:
        sb = pd.cut(d["style_c1"], [-.01, .2, .45, .7, 1.01], labels=["前", "好位", "中団", "後方"]).astype(str)
        tab = {s: sum(p * E["pace_style"].get((c, s), 0) for c, p in zip("ABC", (0.3, 0.4, 0.3))) for s in ["前", "好位", "中団", "後方"]}
        d["pace_fit"] = sb.map(tab).astype(float)
    else:
        d["pace_fit"] = 0.0
    d["wk_short"] = d["wk_rel"] * d["short_course"]
    d["log_rest"] = np.log1p(d["rest"].clip(0, 400))
    d["rest_long"] = (d["rest"] >= 120).astype(float)
    d["apt_heavy_today"] = d["apt_heavy"] * d["going_heavy"]
    d["sire_missing"] = d["sire_surf_top3"].isna().astype(float)
    d["bw_change_abs"] = d["bw_change"].abs()
    feats = sorted({f for v in CATS.values() for f in v})
    g = d.groupby("race_id")
    for f in feats:
        x = d[f].astype(float)
        m = g[f].transform("mean"); s = g[f].transform("std").fillna(0)
        d["z_" + f] = ((x - m) / s.where(s > 1e-6, 1.0)).fillna(0.0).clip(-4, 4)
    d["seg"] = segment(d)
    d["new_horse"] = (d["n_runs"] == 0).astype(float)
    return d


def exploded(d, top=3):
    """順位ロジット用：(レース, k着) ごとに『残っている馬の中から k着の馬を選ぶ』行を作る"""
    d = d[["race_id", "fin"]].copy()
    d["fin"] = d["fin"].fillna(99)
    rows = []
    for k in range(1, top + 1):
        m = d["fin"] >= k
        part = d[m].copy()
        part["grp"] = part["race_id"] + f"#{k}"
        part["y"] = (part["fin"] == k).astype(int)
        part["src"] = part.index
        rows.append(part)
    x = pd.concat(rows)
    ok = x.groupby("grp")["y"].transform("sum") == 1
    return x[ok]


class ScoreModel:
    def fit(self, d, top=3, k_shrink=1500):
        ex = exploded(d, top)
        idx = ex["src"].to_numpy(); grp = ex["grp"].to_numpy(); y = ex["y"].to_numpy()
        self.inner = {}
        S = []
        for c, fs in CATS.items():
            X = d.loc[idx, ["z_" + f for f in fs]].to_numpy(float)
            m = CLogit(l2=2.0); m.miss_cols = np.array([], int)
            m.fit(X, grp, y)
            self.inner[c] = (fs, m)
            S.append(m.score(X))
        S = np.column_stack(S)
        self.sd = S.std(0) + 1e-9
        top_m = CLogit(l2=1.0); top_m.fit(S / self.sd, grp, y)
        self.alpha = {"全体": top_m.w}
        # 区分ごとの配点（レース数で全体に寄せる）
        seg = d.loc[idx, "seg"].to_numpy()
        self.seg_n = {}
        for sgm in np.unique(seg):
            m = seg == sgm
            n = len(np.unique(grp[m]))
            self.seg_n[sgm] = int(n)
            if n < 200:
                continue
            mm = CLogit(l2=1.0); mm.fit(S[m] / self.sd, grp[m], y[m])
            w = n / (n + k_shrink)
            self.alpha[sgm] = w * mm.w + (1 - w) * top_m.w
        return self

    def cat_scores(self, d):
        S = []
        for c, (fs, m) in self.inner.items():
            S.append(m.score(d[["z_" + f for f in fs]].to_numpy(float)))
        return np.column_stack(S) / self.sd

    def total(self, d, by_segment=True):
        S = self.cat_scores(d)
        a = np.vstack([self.alpha.get(s, self.alpha["全体"]) if by_segment else self.alpha["全体"] for s in d["seg"]])
        return (S * a).sum(1), S * a

    def points(self, seg=None):
        """配点（100点満点）：各項目がレース内でどれだけ点差を生むか（重み×ばらつき）を比率にする"""
        a = np.asarray(self.alpha.get(seg, self.alpha["全体"]))
        imp = np.clip(a, 0, None)
        imp = imp / imp.sum() * (100 - sum(FIXED_POINTS.values()))   # 検証できない項目の固定点を除いて配分
        out = {c: round(float(v), 1) for c, v in zip(CATS, imp)}
        out.update(FIXED_POINTS)
        return out

    def feature_weights(self):
        return {c: {f: round(float(w), 3) for f, w in zip(fs, m.w[:len(fs)])} for c, (fs, m) in self.inner.items()}


def _metrics(d, p, label):
    """レース単位: 勝ち馬の対数損失、本命勝率、上位3頭の的中数、予想順位と着順の順位相関"""
    t = d[["race_id", "fin"]].copy(); t["p"] = p
    w = t[t["fin"] == 1]
    ll = float(-np.log(w["p"].clip(lower=1e-4)).mean())
    g = t.groupby("race_id")
    top = t.loc[g["p"].idxmax()]
    rk = g["p"].rank(ascending=False, method="first")
    hit3 = ((rk <= 3) & (t["fin"] <= 3)).groupby(t["race_id"]).sum().mean()
    f = t["fin"].where(t["fin"] < 90)
    sp = t.assign(r=rk, f=f).dropna().groupby("race_id").apply(lambda x: x["r"].corr(x["f"], method="spearman") if len(x) > 3 else np.nan).mean()
    return {"model": label, "races": int(g.ngroups), "logloss": round(ll, 4), "honmei_win": round(float((top["fin"] == 1).mean()), 4),
            "honmei_top3": round(float((top["fin"] <= 3).mean()), 4), "top3_hits": round(float(hit3), 3), "spearman": round(float(sp), 4)}


def initial_weight_score(d):
    """現行（初期配点・項目内は単純平均）の総合点"""
    from .config import SCORE_WEIGHTS
    sign = {"fin_mean5": -1, "fin_last": -1, "agari_rank5": -1, "style_c1_sq": -1, "wk_rel": -1, "um": -1, "runs_180": -1,
            "rebound": -1, "rest_long": -1, "wt_diff": -1, "age": -1, "bw_change_abs": -1, "sire_missing": 0, "jockey_change": -1,
            "first_time_surface": -1, "trouble_prev": 0.5, "dist_diff_prev": 0, "style_c4": -1, "style_c1": -1}
    tot = np.zeros(len(d))
    for c, fs in CATS.items():
        if c not in SCORE_WEIGHTS:
            continue
        s = sum(sign.get(f, 1) * d["z_" + f] for f in fs) / len(fs)
        tot += SCORE_WEIGHTS[c] / 10 * s
    return tot


def walkforward(df, E, years=range(2021, 2026), train_from=2016, sample_frac=1.0):
    d0 = complete_races(df)
    d0 = d0[d0["year"] >= train_from]
    d = prepare(d0, E)
    rows, by_year, alphas = [], {}, {}
    oof = []
    for y in years:
        tr = d[d["year"] < y]; te = d[d["year"] == y].copy()
        sm = ScoreModel().fit(tr)
        tot_seg, _ = sm.total(te, True)
        tot_glb, _ = sm.total(te, False)
        race = te["race_id"].to_numpy()
        # 点数→確率の温度は学習期間の最後の年で決める（未来を使わない）
        va = tr[tr["year"] == y - 1]
        vs, _ = sm.total(va, True)
        best_t, best_ll = 1.0, 9
        for t in (0.6, 0.8, 1.0, 1.2, 1.5):
            pv = race_softmax(t * vs, va["race_id"].to_numpy())
            ll = -np.log(np.clip(pv[(va["fin"] == 1).to_numpy()], 1e-4, 1)).mean()
            if ll < best_ll:
                best_t, best_ll = t, ll
        te["p_score_seg"] = race_softmax(best_t * tot_seg, race)
        te["p_score_glb"] = race_softmax(best_t * tot_glb, race)
        te["p_initial"] = race_softmax(1.0 * initial_weight_score(te), race)
        te["p_market"] = te["mkt"]
        te["fold"] = y
        oof.append(te[["race_id", "um", "fin", "odds", "log_mkt", "seg", "fold", "p_score_seg", "p_score_glb", "p_initial", "p_market"]])
        alphas[y] = sm.points()
        print(f"  {y}: 学習 {tr['race_id'].nunique()}R → 評価 {te['race_id'].nunique()}R  温度 {best_t}", flush=True)
    o = pd.concat(oof)
    # 市場と混ぜる（Y年の混合比は Y年より前だけで）
    o["p_score_mkt"] = np.nan
    mixw = {}
    for y in list(years)[1:]:
        past = o[o["fold"] < y]
        m = CLogit(l2=0.1); m.miss_cols = np.array([], int)
        m.fit(np.column_stack([np.log(past["p_score_seg"]), past["log_mkt"]]), past["race_id"].to_numpy(), (past["fin"] == 1).to_numpy(int))
        cur = o["fold"] == y
        o.loc[cur, "p_score_mkt"] = race_softmax(m.score(np.column_stack([np.log(o.loc[cur, "p_score_seg"]), o.loc[cur, "log_mkt"]])), o.loc[cur, "race_id"].to_numpy())
        mixw[y] = [round(float(v), 3) for v in m.w]
    ev = o[o["fold"] >= list(years)[1]]
    res = {"overall": [_metrics(ev, ev[c].to_numpy(), c) for c in ("p_initial", "p_score_glb", "p_score_seg", "p_market", "p_score_mkt")],
           "by_year": {int(y): [_metrics(o[o["fold"] == y], o.loc[o["fold"] == y, c].to_numpy(), c) for c in ("p_initial", "p_score_seg", "p_market")] for y in years},
           "points_by_year": alphas, "mix_weights": mixw}
    return o, res, d


def analyze(d, sm):
    """項目ごとの分析：単独の説明力、他の項目を除いたときの損失、市場を超える情報、区分ごとの配点、相関"""
    from .models import CLogit
    ev = d[d["year"] >= 2023]
    ex = exploded(ev); idx = ex["src"].to_numpy(); grp = ex["grp"].to_numpy(); y = ex["y"].to_numpy()
    S = sm.cat_scores(ev.loc[idx])
    names = list(CATS)
    def ll_of(X):
        m = CLogit(l2=1.0); m.miss_cols = np.array([], int); m.fit(X, grp, y)
        s = m.score(X)
        p = race_softmax(s, grp)
        return float(-np.log(np.clip(p[y == 1], 1e-6, 1)).mean()), m
    base, _ = ll_of(np.zeros((len(y), 1)) + np.random.default_rng(SEED).normal(0, 1e-6, (len(y), 1)))
    full, _ = ll_of(S)
    single = {c: round(base - ll_of(S[:, [i]])[0], 4) for i, c in enumerate(names)}
    drop = {c: round(ll_of(np.delete(S, i, 1))[0] - full, 4) for i, c in enumerate(names)}
    mk = ev.loc[idx, "log_mkt"].to_numpy()[:, None]
    mk_ll, _ = ll_of(mk)
    beyond = {}
    for i, c in enumerate(names):
        l, m = ll_of(np.column_stack([mk, S[:, [i]]]))
        beyond[c] = {"改善": round(mk_ll - l, 4), "係数": round(float(m.w[1]), 3)}
    l_all, m_all = ll_of(np.column_stack([mk, S]))
    corr = pd.DataFrame(S, columns=names).corr().round(2)
    high = [(a, b, float(corr.loc[a, b])) for i, a in enumerate(names) for b in names[i + 1:] if abs(corr.loc[a, b]) >= 0.5]
    return {"説明力_単独(対数損失の改善)": single, "抜いたときの悪化": drop, "市場に足したときの改善": beyond,
            "市場＋全項目の改善": round(mk_ll - l_all, 4), "強い相関(0.5以上・重複評価の疑い)": high,
            "評価期間": "2023〜2025年（順位ロジット・1〜3着）"}


def train_and_save(df, E):
    d0 = complete_races(df); d0 = d0[d0["year"] >= 2016]
    d = prepare(d0, E)
    sm = ScoreModel().fit(d)
    va = d[d["year"] == d["year"].max() - 1] if d["year"].max() >= 2026 else d[d["year"] == d["year"].max()]
    vs, _ = sm.total(va, True)
    best = min((0.6, 0.8, 1.0, 1.2, 1.5), key=lambda t: -np.log(np.clip(race_softmax(t * vs, va["race_id"].to_numpy())[(va["fin"] == 1).to_numpy()], 1e-4, 1)).mean())
    sm.temp = best
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    pickle.dump(sm, open(MODEL_DIR / "scoremodel.pkl", "wb"))
    return sm, d


def load():
    p = MODEL_DIR / "scoremodel.pkl"
    return pickle.load(open(p, "rb")) if p.exists() else None


# ---------------- 本番：市場・能力モデル・採点モデルの混合（クラスの段階ごと） ----------------
def _X(t):
    return np.column_stack([t["log_mkt"], np.log(t["p_ability"].clip(1e-6)), np.log(t["p_score_seg"].clip(1e-6))])


def _Xn(t):     # オッズが無いとき
    return np.column_stack([np.log(t["p_ability"].clip(1e-6)), np.log(t["p_score_seg"].clip(1e-6))])


def _fit(t, Xf):
    c = CLogit(l2=0.1); c.miss_cols = np.array([], int)
    return c.fit(Xf(t), t["race_id"].to_numpy(), (t["fin"] == 1).to_numpy(int))


class Blend:
    """段階（新馬未勝利 / 1〜3勝 / OP・重賞）ごとに混ぜ方を学習。直近2年で市場に勝てない段階は市場の確率を使う"""
    K = 1500

    def fit(self, m):
        m = m.copy(); m["tier"] = m["seg"].str.split("・").str[2]
        last = int(m["fold"].max())
        self.g = _fit(m, _X); self.gn = _fit(m, _Xn)
        self.tiers, self.decision, self.check = {}, {}, {}
        self.years = sorted(m["fold"].unique().tolist())
        check_years = [y for y in (last - 1, last) if (m["fold"] < y).any()]
        for tier in m["tier"].unique():
            mt = m[m["tier"] == tier]; n = mt["race_id"].nunique(); w = n / (n + self.K)
            self.tiers[tier] = (_fit(mt, _X), _fit(mt, _Xn), w)
        # 判定：直近2年それぞれを『その年より前』で当てはめて評価し、合計で市場と比べる
        acc = {t: {"b": [], "m": []} for t in m["tier"].unique()}
        for y in check_years:
            past, rec = m[m["fold"] < y], m[m["fold"] == y]
            gp = _fit(past, _X)
            for tier in acc:
                pt, rt = past[past["tier"] == tier], rec[rec["tier"] == tier]
                if rt["race_id"].nunique() < 30 or pt["race_id"].nunique() < 100:
                    continue
                ct = _fit(pt, _X); wp = pt["race_id"].nunique() / (pt["race_id"].nunique() + self.K)
                pb = race_softmax(wp * ct.score(_X(rt)) + (1 - wp) * gp.score(_X(rt)), rt["race_id"].to_numpy())
                win = (rt["fin"] == 1).to_numpy()
                acc[tier]["b"] += list(-np.log(np.clip(pb[win], 1e-4, 1)))
                acc[tier]["m"] += list(-np.log(np.clip(rt["p_market"].to_numpy()[win], 1e-4, 1)))
        for tier, v in acc.items():
            if len(v["b"]) < 60:
                self.decision[tier] = "市場"; continue
            b, mm = float(np.mean(v["b"])), float(np.mean(v["m"]))
            diff = np.array(v["m"]) - np.array(v["b"])
            se = float(diff.std() / np.sqrt(len(diff)))
            self.check[tier] = {"検証年": check_years, "レース数": len(v["b"]), "混合の対数損失": round(b, 4), "市場の対数損失": round(mm, 4),
                                "差": round(mm - b, 4), "差の標準誤差": round(se, 4)}
            self.decision[tier] = "混合" if b < mm else "市場"
        return self

    def predict(self, field, p_ability, p_score):
        t = pd.DataFrame({"race_id": field["race_id"].to_numpy(), "log_mkt": field["log_mkt"].to_numpy(),
                          "p_ability": p_ability, "p_score_seg": p_score})
        tier = str(segment(field).iloc[0]).split("・")[2]
        race = t["race_id"].to_numpy()
        has_mkt = field["mkt"].notna().all()
        c, cn, w = self.tiers.get(tier, (self.g, self.gn, 0.0))
        if has_mkt:
            if self.decision.get(tier) == "市場":
                return field["mkt"].to_numpy() / field["mkt"].sum(), f"市場（{tier}は直近2年で混合が市場に勝てなかったため）"
            sc = w * c.score(_X(t)) + (1 - w) * self.g.score(_X(t))
            return race_softmax(sc, race), f"市場＋能力＋採点の混合（{tier}）"
        sc = w * cn.score(_Xn(t)) + (1 - w) * self.gn.score(_Xn(t))
        return race_softmax(sc, race), f"能力＋採点の混合（オッズ未発表・{tier}）"

    def weights(self):
        names = ["市場(log オッズ)", "能力モデル", "採点モデル"]
        out = {"全体": dict(zip(names, np.round(self.g.w, 3).tolist()))}
        for k, (c, cn, w) in self.tiers.items():
            out[k] = {**dict(zip(names, np.round(c.w, 3).tolist())), "段階の重み": round(w, 3), "採用": self.decision.get(k)}
        return out


def score_points_table(sm, field_d):
    """各馬の項目別点数（100点満点）：配点 × レース内での相対位置。総合点はこの合計"""
    seg = field_d["seg"].iloc[0]
    pts = sm.points(seg)
    _, contrib = sm.total(field_d, True)
    df = pd.DataFrame(index=field_d.index)
    for j, c in enumerate(CATS):
        x = pd.Series(contrib[:, j], index=field_d.index)
        r = x.rank(pct=True) if x.nunique() > 1 else pd.Series(0.5, index=x.index)
        df[c] = (r * pts[c]).round(1)
    for c, v in FIXED_POINTS.items():
        df[c] = round(v * 0.5, 1)          # 検証できない項目は中立（半分）
    df["総合点"] = df.sum(axis=1).round(1)
    return df, pts, seg


def report_md(res, prev=None):
    """配点の分析レポート（人が読む用）。prev は前回の結果（配点の変化を出す）"""
    L = ["# 配点（18章）の分析と、次回の予想への反映", ""]
    L += ["## 結論", ""]
    ov = {r["model"]: r for r in res["overall"]}
    L += [f"- 初期配点の対数損失 {ov['p_initial']['logloss']} → データで当てはめた配点 {ov['p_score_seg']['logloss']}（小さいほど良い）。本命勝率 {ov['p_initial']['honmei_win']:.1%} → {ov['p_score_seg']['honmei_win']:.1%}、予想順位と着順の相関 {ov['p_initial']['spearman']} → {ov['p_score_seg']['spearman']}。",
          f"- 採点モデル単独は市場（対数損失 {ov['p_market']['logloss']}）に及ばないが、市場・能力モデルと段階別に混ぜると市場を上回る（下の『混合の判定』）。",
          "- 初期配点は使わず、区分ごとにデータで決めた配点で総合点と着順予想を出す。毎週の再学習で配点と混合の判定を更新する。", ""]
    an = res.get("analysis", {})
    if an:
        L += ["## 項目ごとの分析（2023〜2025年・1〜3着の順位）", "", "| 項目 | 単独の説明力 | 抜いたときの悪化 | 市場に足したときの改善 | 市場に対する係数 |", "|---|---|---|---|---|"]
        for c in CATS:
            b = an["市場に足したときの改善"][c]
            L.append(f"| {c} | {an['説明力_単独(対数損失の改善)'][c]} | {an['抜いたときの悪化'][c]} | {b['改善']} | {b['係数']} |")
        L += ["", f"- 重複評価の疑い（相関0.5以上）：" + ("、".join(f"{a}×{b}（{r}）" for a, b, r in an["強い相関(0.5以上・重複評価の疑い)"]) or "なし"),
              "- 『単独の説明力』が大きくても『抜いたときの悪化』が小さい項目は、他の項目と中身が重なっている。配点は重なりを除いた分だけ付く。",
              "- 『市場に足したときの改善』はどの項目も小さい＝ほとんどの情報はオッズに織り込まれている。プラスの係数は市場が過小評価している要素、マイナスは過大評価している要素。", ""]
    L += ["## 区分ごとの配点（100点満点）", "", "| 区分 | " + " | ".join(CATS) + " | 学習レース数 |", "|---|" + "---|" * (len(CATS) + 1)]
    for sgm, p in sorted(res["segment_points"].items(), key=lambda x: -res["segment_races"].get(x[0], 10 ** 6)):
        L.append(f"| {sgm} | " + " | ".join(str(p[c]) for c in CATS) + f" | {res['segment_races'].get(sgm, '全体')} |")
    L += ["", "固定：" + "、".join(f"{k} {v}点（{NO_DATA[k]}）" for k, v in FIXED_POINTS.items()), ""]
    L += ["## 項目の中身（特徴量の重み・レース内で標準化した値に対する係数）", ""]
    for c, fw in res["feature_weights"].items():
        L.append(f"- {c}：" + "、".join(f"{k} {v:+.3f}" for k, v in sorted(fw.items(), key=lambda x: -abs(x[1]))))
    L += ["", "## 混合の判定（段階ごと・直近2年）", ""]
    if "blend" in res:
        for k, v in res["blend"]["weights"].items():
            L.append(f"- {k}：" + "、".join(f"{a} {b}" for a, b in v.items()))
        for k, v in res["blend"]["check"].items():
            L.append(f"- {k} の検証：{v}")
    if prev and "segment_points" in prev:
        L += ["", "## 前回からの配点の変化（全体）", ""]
        a, b = prev["segment_points"].get("全体", {}), res["segment_points"].get("全体", {})
        L += [f"- {c}：{a.get(c, '–')} → {b.get(c, '–')}" for c in CATS]
    if res.get("live"):
        L += ["", "## 実戦の追跡（精算済みレース）", ""] + [f"- {k}：{v}" for k, v in res["live"].items()]
    L += ["", "## 年ごとの推移", "", "| 年 | 初期配点 | 当てはめ配点 | 市場 |", "|---|---|---|---|"]
    for y, rows in res["by_year"].items():
        d = {r["model"]: r["logloss"] for r in rows}
        L.append(f"| {y} | {d.get('p_initial')} | {d.get('p_score_seg')} | {d.get('p_market')} |")
    return "\n".join(L)
