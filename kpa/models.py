# -*- coding: utf-8 -*-
"""19・20章: モデル比較とウォークフォワード検証。

  market   : 単勝オッズだけ（市場モデル）
  clogit   : 条件付きロジスティック回帰（L2正則化）= Plackett-Luce の1着部分。オッズなし
  gbm      : 勾配ブースティング（sklearn HistGradientBoosting）。オッズなし。レース内で正規化
  ability  : clogit と gbm の重み付きアンサンブル（オッズなしの能力モデル）
  stack    : ability と market を条件付きロジットで混ぜる（市場情報ありモデル）

年 Y の評価には『Y年より前』の年だけで学習したモデルを使う（時系列分割・ウォークフォワード）。
stack の混合比も、Y年より前の年の予測（out-of-fold）だけで決める。
"""
import json
import pickle
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from .features import ABILITY_FEATURES
from .config import MODEL_DIR, OUT_DIR, WALK_YEARS, SEED


# ---------------- 条件付きロジット ----------------
class CLogit:
    def __init__(self, l2=1.0):
        self.l2 = l2

    def _prep(self, X, fit=False):
        X = X.astype(float)
        if fit:
            self.mu = np.nanmean(X, 0); self.sd = np.nanstd(X, 0) + 1e-9
        Z = (X - self.mu) / self.sd
        miss = np.isnan(Z)
        Z[miss] = 0.0
        return np.hstack([Z, miss[:, self.miss_cols] if hasattr(self, "miss_cols") else miss[:, :0]])

    def fit(self, X, race, y):
        X = np.asarray(X, float)
        self.miss_cols = np.where(np.isnan(X).mean(0) > 0.05)[0]
        Z = self._prep(X, fit=True)
        order = np.argsort(race, kind="stable"); Z, race, y = Z[order], np.asarray(race)[order], np.asarray(y)[order]
        starts = np.r_[0, np.flatnonzero(race[1:] != race[:-1]) + 1]
        ok = np.add.reduceat(y, starts) == 1                      # 勝ち馬がちょうど1頭のレースだけ
        keep = np.repeat(ok, np.diff(np.r_[starts, len(race)]))
        Z, race, y = Z[keep], race[keep], y[keep]
        starts = np.r_[0, np.flatnonzero(race[1:] != race[:-1]) + 1]
        n = len(starts)
        def f(w):
            s = Z @ w
            m = np.maximum.reduceat(s, starts)
            e = np.exp(s - np.repeat(m, np.diff(np.r_[starts, len(s)])))
            den = np.add.reduceat(e, starts)
            lse = m + np.log(den)
            ll = (s * y).sum() - lse.sum()
            p = e / np.repeat(den, np.diff(np.r_[starts, len(s)]))
            g = Z.T @ (y - p)
            return -ll / n + self.l2 * w @ w / n, -g / n + 2 * self.l2 * w / n
        r = minimize(f, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 400})
        self.w = r.x
        return self

    def score(self, X):
        return self._prep(np.asarray(X, float)) @ self.w


def race_softmax(score, race):
    s = pd.Series(score)
    m = s.groupby(np.asarray(race)).transform("max")
    e = np.exp(s - m)
    return (e / e.groupby(np.asarray(race)).transform("sum")).to_numpy()


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_gbm(X, y):
    m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200,
                                       l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                       n_iter_no_change=30, random_state=SEED)
    return m.fit(X, y)


def fit_mix(cols, race, y):
    """複数の対数確率を条件付きロジットで混ぜる（係数＝重み）"""
    m = CLogit(l2=0.1)
    m.miss_cols = np.array([], int)
    X = np.column_stack(cols)
    m.mu = np.zeros(X.shape[1]); m.sd = np.ones(X.shape[1])
    Z = X
    order = np.argsort(race, kind="stable"); Z, r, yy = Z[order], np.asarray(race)[order], np.asarray(y)[order]
    starts = np.r_[0, np.flatnonzero(r[1:] != r[:-1]) + 1]
    ok = np.add.reduceat(yy, starts) == 1
    keep = np.repeat(ok, np.diff(np.r_[starts, len(r)]))
    m2 = CLogit(l2=0.1); m2.fit(Z[keep], r[keep], yy[keep])
    return m2


class Engine:
    """学習済み一式（能力モデル＋市場混合）"""
    def fit(self, df, mix_oof=None):
        d = df[df["fin"].notna()]
        X = d[ABILITY_FEATURES].to_numpy(float); y = (d["fin"] == 1).to_numpy(int); race = d["race_id"].to_numpy()
        self.cl = CLogit(l2=5.0).fit(X, race, y)
        self.gbm = fit_gbm(X, y)
        if mix_oof is not None:
            self.w_ab, self.mix = mix_oof
        else:
            self.w_ab, self.mix = 0.5, None
        return self

    def predict(self, df):
        X = df[ABILITY_FEATURES].to_numpy(float); race = df["race_id"].to_numpy()
        p_cl = race_softmax(self.cl.score(X), race)
        p_gb = race_softmax(logit(self.gbm.predict_proba(X)[:, 1]), race)
        p_ab = race_softmax(self.w_ab * np.log(p_cl) + (1 - self.w_ab) * np.log(p_gb), race)
        out = pd.DataFrame({"p_clogit": p_cl, "p_gbm": p_gb, "p_ability": p_ab}, index=df.index)
        if self.mix is not None and df["mkt"].notna().all():
            out["p_stack"] = race_softmax(self.mix.score(np.column_stack([np.log(p_ab), df["log_mkt"].to_numpy()])), race)
        else:
            out["p_stack"] = np.nan
        return out


# ---------------- 評価指標 ----------------
def metrics(d, pcol, payouts=None):
    """d: 1行1頭（race_id, fin, odds, pcol）。レース単位の指標"""
    d = d[d[pcol].notna()]
    g = d.groupby("race_id")
    winners = d[d["fin"] == 1]
    winners = winners[winners["race_id"].map(g.size()) > 1]
    ll = -np.log(winners[pcol].clip(lower=1e-4)).mean()
    d = d.assign(y=(d["fin"] == 1).astype(float))
    brier = ((d[pcol] - d["y"]) ** 2).groupby(d["race_id"]).sum().mean()
    top = d.loc[g[pcol].idxmax()]
    hon_w = (top["fin"] == 1).mean(); hon_3 = (top["fin"] <= 3).mean()
    rk = g[pcol].rank(ascending=False, method="first")
    cover3 = ((rk <= 3) & (d["fin"] <= 3)).groupby(d["race_id"]).sum().mean() / 3
    # 単勝：本命を毎レース100円 / 期待値1.1以上を100円（確定オッズを使うので実際より楽観的）
    roi_hon = (np.where(top["fin"] == 1, top["odds"], 0)).sum() / len(top)
    ev = d[(d[pcol] * d["odds"] >= 1.10) & (d[pcol] >= 0.02)]
    ret = np.where(ev["fin"] == 1, ev["odds"], 0.0)
    roi_ev = ret.sum() / max(len(ev), 1)
    eq = np.cumsum(ret - 1.0)
    dd = float((np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq]).max()) if len(eq) else 0.0
    rng = np.random.default_rng(SEED)
    bs = [rng.choice(ret, len(ret)).mean() for _ in range(300)] if len(ret) > 10 else [np.nan]
    return {"races": int(g.ngroups), "logloss": round(float(ll), 4), "brier": round(float(brier), 4),
            "honmei_win": round(float(hon_w), 4), "honmei_top3": round(float(hon_3), 4), "top3_cover": round(float(cover3), 4),
            "roi_honmei": round(float(roi_hon) * 100, 1), "ev_bets": int(len(ev)), "roi_ev": round(float(roi_ev) * 100, 1),
            "roi_ev_ci95": [round(float(np.nanpercentile(bs, 2.5)) * 100, 1), round(float(np.nanpercentile(bs, 97.5)) * 100, 1)],
            "max_drawdown_units": round(dd, 1)}


def calibration(d, pcol, bins=(0, .02, .05, .1, .15, .2, .3, .4, .6, 1)):
    d = d[d[pcol].notna()]
    b = pd.cut(d[pcol], bins)
    t = d.groupby(b, observed=True).agg(n=("fin", "size"), pred=(pcol, "mean"), act=("fin", lambda x: (x == 1).mean()))
    return [{"bin": str(i), "n": int(r.n), "pred": round(r.pred, 4), "actual": round(r.act, 4)} for i, r in t.iterrows()]


def complete_races(df):
    """着順・オッズがそろっていて勝ち馬がちょうど1頭のレースだけ（行ではなくレース単位で選ぶ）"""
    g = df.groupby("race_id")
    ok = (g["fin"].apply(lambda x: x.notna().mean() >= 0.8) & g["fin"].apply(lambda x: (x == 1).sum() == 1)
          & g["odds"].apply(lambda x: x.notna().all() and (x > 0).all()) & (g.size() >= 2))
    return df[df["race_id"].isin(ok[ok].index)]


def walkforward(df, years=WALK_YEARS, train_from=2016):
    """年ごとに『それより前だけで学習 → その年で評価』"""
    d = complete_races(df).copy()
    d["p_market"] = d["mkt"]
    oof = []
    for y in years:
        tr = d[(d["year"] >= train_from) & (d["year"] < y)]
        te = d[d["year"] == y].copy()
        eng = Engine().fit(tr)
        # 能力アンサンブルの重みは学習期間の最後の1年で決める（未来は使わない）
        te_p = eng.predict(te)
        te = te.join(te_p)
        te["fold"] = y
        oof.append(te)
        print(f"  {y}: 学習 {tr['race_id'].nunique()}R → 評価 {te['race_id'].nunique()}R", flush=True)
    o = pd.concat(oof)
    # stack（市場あり）: Y年の混合比は Y年より前の oof だけで決める
    o["p_stack"] = np.nan
    mixes = {}
    for y in years[1:]:
        past = o[o["fold"] < y]
        mix = fit_mix([np.log(past["p_ability"].to_numpy()), past["log_mkt"].to_numpy()], past["race_id"].to_numpy(),
                      (past["fin"] == 1).to_numpy(int))
        cur = o["fold"] == y
        o.loc[cur, "p_stack"] = race_softmax(mix.score(np.column_stack([np.log(o.loc[cur, "p_ability"]), o.loc[cur, "log_mkt"]])),
                                             o.loc[cur, "race_id"].to_numpy())
        mixes[y] = [round(float(w), 3) for w in mix.w]
    res = {"by_year": {}, "overall": {}, "mix_weights": mixes}
    models = ["p_market", "p_clogit", "p_gbm", "p_ability", "p_stack"]
    for y in years:
        res["by_year"][y] = {m: metrics(o[o["fold"] == y], m) for m in models if o.loc[o["fold"] == y, m].notna().any()}
    ev_years = o[o["fold"] >= years[1]]
    res["overall"] = {m: metrics(ev_years, m) for m in models}
    res["calibration"] = {m: calibration(ev_years, m) for m in ("p_market", "p_ability", "p_stack")}
    # 採用モデル：対数損失が最小のもの。高度なモデルが単純なモデルを上回らなければ単純な方
    order = sorted(models, key=lambda m: res["overall"][m]["logloss"])
    res["chosen"] = order[0]
    res["note"] = ("市場（単勝オッズ）より対数損失が小さいモデルがない場合は市場モデルを採用する。"
                   "回収率は確定オッズで計算しているため、発売中に買う実際の回収率より楽観的になる。")
    return o, res


def train_production(df, res):
    """全期間で学習した本番モデルを保存（stack の混合比は最新の oof で）"""
    d = complete_races(df[df["year"] >= 2016])
    eng = Engine().fit(d)
    last = max(res["mix_weights"]) if res["mix_weights"] else None
    if last:
        m = CLogit(); m.miss_cols = np.array([], int); m.mu = np.zeros(2); m.sd = np.ones(2); m.w = np.array(res["mix_weights"][last])
        eng.mix = m
    eng.chosen = res["chosen"]
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_DIR / "engine.pkl", "wb") as f:
        pickle.dump(eng, f)
    return eng


def load_engine():
    with open(MODEL_DIR / "engine.pkl", "rb") as f:
        return pickle.load(f)
