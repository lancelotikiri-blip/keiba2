# -*- coding: utf-8 -*-
"""競馬予想AI（プロンプト準拠版）

  python run.py train                 特徴量を作り、ウォークフォワード検証（19・20章）→ 本番モデルを保存
  python run.py predict               競馬最終の出走予定（pending_entries）の全レースを予想
  python run.py predict --asof 202506050811 ...   過去レースを『結果を伏せて』予想（試験用）
  python run.py watch --part am|pm    開催中ずっと動かし、各レースの発走5分前にオッズを取り直して予想を更新
  python run.py settle                予想したレースのうち結果が出たものを精算・検証
  python run.py site                  docs/（GitHub Pages）を作り直す
  python run.py cycle                 settle → predict → site（自動実行用）
  python run.py holdout               学習〜2022 / 検証2023〜24 / テスト2025〜26 の完全分割バックテスト
"""
import argparse
import datetime as dt
import json
import pickle
import sys
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from kpa import data, features, models, trends, scenarios, pipeline, report, betting, scorefit, daycond
from kpa.jsonio import dump
from kpa.config import OUT_DIR, CACHE_DIR, SITE_DIR, N_SIM, MODEL_DIR

JST = dt.timezone(dt.timedelta(hours=9))
WATCH_SPLIT = (13, 5)             # 監視の午前・午後の境（発走時刻）。1つの処理は6時間までなので2つに分ける


def _feat(upcoming=None, refresh=False):
    cache = CACHE_DIR / "features.pkl"
    if upcoming is None and cache.exists() and not refresh:
        return pd.read_pickle(cache)
    hist = data.load_history(use_cache=not refresh)
    df = features.build(hist, upcoming)
    if upcoming is None:
        df.to_pickle(cache)
    return df


def _effects(df):
    p = MODEL_DIR / "effects.pkl"
    if p.exists():
        return pickle.load(open(p, "rb"))
    E = scenarios.learn_effects(df)
    pickle.dump(E, open(p, "wb"))
    return E


def cmd_train(a):
    df = _feat(refresh=True)
    print("ウォークフォワード検証（能力モデル） …", flush=True)
    o, res = models.walkforward(df)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dump(res, OUT_DIR / "walkforward.json", indent=1)
    models.train_production(df, res)
    (MODEL_DIR / "effects.pkl").unlink(missing_ok=True)
    E = _effects(df)
    print(json.dumps({m: {k: v[k] for k in ("logloss", "honmei_win", "honmei_top3")} for m, v in res["overall"].items()}, ensure_ascii=False))
    train_score(df, E, o)


def train_score(df, E, ability_oof):
    """18章: 配点をデータで決め、市場・能力モデルと段階ごとに混ぜる。結果を次回の予想に使う"""
    from kpa import scorefit
    print("ウォークフォワード検証（採点モデル） …", flush=True)
    so, sres, d = scorefit.walkforward(df, E)
    prev_p = OUT_DIR / "score_walkforward.json"
    prev = json.loads(prev_p.read_text(encoding="utf-8")) if prev_p.exists() else None
    sm_an = scorefit.ScoreModel().fit(d[d["year"] < 2023])
    sres["analysis"] = scorefit.analyze(d, sm_an)
    m = so.merge(ability_oof[["race_id", "um", "p_ability"]], on=["race_id", "um"], how="left").dropna(subset=["p_ability"])
    blend = scorefit.Blend().fit(m)
    sm, _ = scorefit.train_and_save(df, E)
    pickle.dump(blend, open(MODEL_DIR / "blend.pkl", "wb"))
    sres["segment_points"] = {s: sm.points(s) for s in sm.alpha}
    sres["segment_races"] = sm.seg_n
    sres["feature_weights"] = sm.feature_weights()
    sres["blend"] = {"weights": blend.weights(), "check": blend.check}
    tr = OUT_DIR / "category_tracking.csv"
    if tr.exists():
        t = pd.read_csv(tr)
        sres["live"] = {c: f"上位3頭のうち平均 {g.mean():.2f}頭が3着内（{len(g)}レース）" for c, g in t.groupby("項目")["的中頭数"]}
    dump(sres, OUT_DIR / "score_walkforward.json", indent=1)
    (OUT_DIR / "score_analysis.md").write_text(scorefit.report_md(sres, prev), encoding="utf-8")
    print("配点（全体）:", sm.points("全体"))
    print("混合の判定:", blend.decision)


def odds_map_for(race_id, field):
    m = {}
    od = data.latest_odds([race_id])
    for _, r in od.iterrows():
        m[(r["bet_type"], str(r["combo"]))] = float(r["odds"])
    if not any(k[0] == "tan" for k in m):
        for _, h in field.iterrows():
            if pd.notna(h["odds"]) and pd.notna(h["um"]):
                m[("tan", str(int(h["um"])))] = float(h["odds"])
    return m


def odds_moves(race_id):
    """17章: 単勝オッズの時系列（最初・最後・変化率）"""
    h = data.odds_history(race_id)
    if not len(h):
        return {}
    t = h[h["bet_type"] == "tan"].copy()
    if not len(t):
        return {}
    g = t.groupby("combo")["odds"]
    mv = pd.DataFrame({"first": g.first(), "last": g.last()})
    mv["change"] = mv["last"] / mv["first"] - 1
    f = h[h["bet_type"] == "fuku"].groupby("combo")["odds"].last()
    mv["fuku"] = f
    mv["tan_fuku_ratio"] = mv["last"] / mv["fuku"]
    return {"records": int(len(t)), "from": str(t["ts"].min()), "to": str(t["ts"].max()),
            "moves": mv.round(3).reset_index().to_dict("records")}


def _blend():
    p = MODEL_DIR / "blend.pkl"
    return pickle.load(open(p, "rb")) if p.exists() else None


def context(df):
    """レースごとに読み直さなくてよいもの（監視中は使い回す）"""
    return {"eng": models.load_engine(), "E": _effects(df), "hb": trends.add_bins(df), "sm": scorefit.load(), "blend": _blend()}


def _snapshot(field, label):
    """予想に使った単勝オッズの控え"""
    if not len(field) or not field["odds"].notna().all():
        return []
    return [{"時点": label, "取得": dt.datetime.now(JST), "発表": None, "tan": {str(int(u)): float(o) for u, o in zip(field["um"], field["odds"])}}]


def _update_info(prev, res, snaps):
    """前の予想からの変化（印・勝率・オッズ）"""
    old = {h["馬名"]: h for h in prev.get("horses", [])}
    rows = []
    for h in res["horses"]:
        o = old.get(h["馬名"])
        if o:
            rows.append({"馬番": h["馬番"], "馬名": h["馬名"], "前の印": prev["marks"].get(h["馬名"], ""), "今の印": res["marks"].get(h["馬名"], ""),
                         "前の勝率": o["勝率"], "今の勝率": h["勝率"], "前のオッズ": o["実際の単勝オッズ"], "今のオッズ": h["実際の単勝オッズ"]})
    now = {h["馬名"] for h in res["horses"]}
    key = lambda r: {(t["bet"], t["組番"]) for t in (r["bets"].get("期待値重視") or {}).get("tickets", [])}
    ja = lambda s: [f"{betting.BET_JA[b]} {c}" for b, c in sorted(s)]
    return {"前の予想": prev["status"]["分析日時"], "前の段階": prev["status"]["段階"], "馬": rows, "取消": [n for n in old if n not in now],
            "増えた買い目": ja(key(res) - key(prev)), "消えた買い目": ja(key(prev) - key(res))} if rows else None


def predict_races(df, race_ids, hide_results=False, now=None, ctx=None, live=None):
    """live: {race_id: {odds_map, cond, final, snaps, post, field}}（当日の情報。無くてもよい）"""
    ctx = ctx or context(df)
    live = live or {}
    eng = ctx["eng"]
    wf = json.load(open(OUT_DIR / "walkforward.json", encoding="utf-8")) if (OUT_DIR / "walkforward.json").exists() else None
    E, hb = ctx["E"], ctx["hb"]
    outdir = OUT_DIR / "races"; outdir.mkdir(parents=True, exist_ok=True)
    done = []
    for rid in race_ids:
        lv = live.get(str(rid), {})
        field = (lv["field"] if "field" in lv else df[df["race_id"] == str(rid)]).sort_values("um").copy()
        if len(field) < 2:
            continue
        actual = field[["name", "fin"]].copy()
        if hide_results:
            field["fin"] = np.nan
        race = field.iloc[0].to_dict()
        pred = eng.predict(field)
        sm, blend = ctx["sm"], ctx["blend"]
        fd = None
        if sm is not None:
            fd = scorefit.prepare(field, E)
            tot, _ = sm.total(fd, True)
            pred["p_score"] = models.race_softmax(getattr(sm, "temp", 1.0) * tot, fd["race_id"].to_numpy())
            if blend is not None:
                pf, label = blend.predict(fd, pred["p_ability"].to_numpy(), pred["p_score"].to_numpy())
                pred["p_final"] = pf; pred.attrs["label"] = label
        res = pipeline.run_race(field, race, hb[hb["race_id"] != str(rid)], E, pred, lv.get("odds_map") or odds_map_for(rid, field), odds_moves(rid), now=now,
                                score=(sm, fd), live=lv)
        f = outdir / f"{rid}.json"
        if not hide_results:
            prev = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
            snaps = lv.get("snaps") or _snapshot(field, res["status"]["段階"].split("：")[-1])
            res["odds_snapshots"] = ((prev or {}).get("odds_snapshots") or []) + snaps
            if lv.get("final"):
                s = snaps[-1]
                res["live"] = {"オッズ取得": s["取得"].strftime("%H:%M:%S"), "オッズ発表": s["発表"].strftime("%H:%M:%S") if s["発表"] else None,
                               "発走": lv["post"].strftime("%H:%M"), "発走の何分前": round((lv["post"] - s["取得"]).total_seconds() / 60, 1),
                               "発表は発走の何分前": round((lv["post"] - s["発表"]).total_seconds() / 60, 1) if s["発表"] else None}
            res["update"] = _update_info(prev, res, snaps) if prev else None
        if hide_results:
            res["actual_hidden"] = actual.dropna().sort_values("fin").head(5)["name"].tolist()
        dump(res, f)
        (outdir / f"{rid}.md").write_text(report.md(res, wf), encoding="utf-8")
        done.append(rid)
        top = sorted(res["horses"], key=lambda h: -h["勝率"])[:3]
        print(f"  {rid} {race.get('race_name')}: " + " / ".join(f"{res['marks'].get(h['馬名'],'')}{h['馬名']} {h['勝率']:.0%}" for h in top), flush=True)
    return done


def cmd_predict(a):
    if a.asof:
        df = _feat()
        predict_races(df, a.asof, hide_results=True, now=dt.datetime.now(JST))
        return
    up = data.load_upcoming()
    if not len(up):
        print("出走予定（pending_entries）がありません。競馬最終の daily 実行後に再実行してください。")
        return
    df = _feat(upcoming=up)
    ids = sorted(up["race_id"].unique())
    if a.date:
        want = {"today": dt.datetime.now(JST).strftime("%Y-%m-%d"),
                "tomorrow": (dt.datetime.now(JST) + dt.timedelta(days=1)).strftime("%Y-%m-%d")}.get(a.date, a.date)
        ids = [r for r in ids if str(up.loc[up["race_id"] == r, "date"].iloc[0])[:10] == want]
    ids = [r for r in ids if not _keep(r, up)]
    print(f"予想: {len(ids)}レース")
    if not ids:
        return
    predict_races(df, ids, live=_day_conditions(df, ids))


def _keep(rid, up):
    """発走5分前の予想が済んだレースと、発走30分前を過ぎたレースは作り直さない（朝の処理が遅れて動いても上書きしない）"""
    f = OUT_DIR / "races" / f"{rid}.json"
    if f.exists() and json.loads(f.read_text(encoding="utf-8")).get("live"):
        return True
    r = up[up["race_id"] == rid].iloc[0]
    post = pd.to_datetime(f"{str(r['date'])[:10]} {r['post_time']}", errors="coerce")
    return pd.notna(post) and dt.datetime.now(JST).replace(tzinfo=None) > post - dt.timedelta(minutes=30)


def _day_conditions(df, ids):
    """前日夜・当日朝の予想に付ける条件（クッション値・含水率・風の予報）。当日傾向はまだ無い"""
    coef, out = daycond.load_coef(), {}
    d = df[df["race_id"].isin(ids)]
    baba, today = daycond.fetch_baba(), dt.datetime.now(JST).date()
    for day, g in d.groupby(d["date"].dt.date):
        wind = daycond.fetch_wind(sorted(g["venue"].unique()), day)
        for rid, f in g.groupby("race_id"):
            out[rid] = {"cond": daycond.make(f, baba if (day - today).days <= 2 else {}, wind, None, coef)}
            if day != today and out[rid]["cond"]["馬場"]:     # 前日に出す予想では、今日の測定値は『当日の値』ではない
                out[rid]["cond"]["馬場"] = {**out[rid]["cond"]["馬場"], "クッション値は当日": False, "含水率は当日": False}
    return out


def cmd_watch(a):
    """開催中ずっと動き、担当する各レースの発走5分前に予想を作り直す"""
    from kpa import live, site
    day = dt.datetime.now(JST).date()
    at = lambda h, m: dt.datetime(day.year, day.month, day.day, h, m, tzinfo=JST)
    split = at(*WATCH_SPLIT)
    start, end = (at(0, 0), split) if a.part == "am" else (split, at(23, 59))
    up = data.load_upcoming()
    if not len(up) or not (up["date"].dt.date == day).any():
        print(f"{day} は開催がない（出走予定がない）ため終了します"); return
    ctx = {}

    def one(df, rid, field, lv):
        if not ctx:
            ctx.update(context(df))
        predict_races(df, [rid], ctx=ctx, live={rid: {**lv, "field": field}})

    live.watch(up, lambda u: _feat(upcoming=u), one, site.build, start, end, day)


def cmd_settle(a):
    """結果が出たレースの的中・回収・確率の当たり具合を記録"""
    pay = data.load_payouts()
    hist = data.load_history(use_cache=False)
    rows, tracking_rows = [], []
    for f in sorted((OUT_DIR / "races").glob("*.json")):
        res = json.load(open(f, encoding="utf-8"))
        rid = res["race"]["race_id"]
        h = hist[hist["race_id"] == rid]
        if not len(h) or h["fin"].notna().sum() < 3:
            continue
        fin = dict(zip(h["name"], h["fin"]))
        num = {int(u): n for u, n in zip(h["um"], h["name"]) if pd.notna(u)}
        pr = pay[pay["race_id"] == rid]
        pm = {(r["bet_type"], str(r["combo"]).replace(" ", "")): float(r["payout"]) for _, r in pr.iterrows()}
        win = next((n for n, v in fin.items() if v == 1), None)
        ph = {x["馬名"]: x["勝率"] for x in res["horses"]}
        hon = next((n for n, m in res["marks"].items() if m == "◎"), None)
        rec = {"race_id": rid, "date": res["race"]["date"][:10], "race_name": res["race"]["race_name"], "winner": win,
               "honmei": hon, "honmei_fin": fin.get(hon), "logloss": -np.log(max(ph.get(win, 1e-4), 1e-4)),
               "brier": sum((p - (1 if n == win else 0)) ** 2 for n, p in ph.items())}
        rec["stage"] = res["status"]["段階"].split("：")[0]
        rec["odds_min_before"] = (res.get("live") or {}).get("発表は発走の何分前")
        pc = {x["馬名"]: x.get("当日条件込み勝率（参考）") for x in res["horses"]}
        rec["logloss_cond"] = -np.log(max(pc[win], 1e-4)) if pc.get(win) else np.nan
        fo = dict(zip(h["name"], h["odds"]))
        rat = [fo[x["馬名"]] / x["実際の単勝オッズ"] for x in res["horses"] if x["実際の単勝オッズ"] and pd.notna(fo.get(x["馬名"]))]
        rec["final_odds_gap"] = float(np.median(np.abs(np.log(rat)))) if rat else np.nan
        for k, s in res["bets"].items():
            cost = ret = 0; hit = 0
            for t in s["tickets"]:
                cost += 100
                key = str(t["組番"])
                if t["bet"] == "umatan":
                    key = key.replace("-", "->")
                elif t["bet"] == "sanrentan":
                    key = key.replace(">", "->")
                p = pm.get((t["bet"], key))
                if p:
                    ret += p; hit += 1
            rec[f"{k}_cost"] = cost; rec[f"{k}_return"] = ret; rec[f"{k}_hit"] = hit
        rows.append(rec)
        top3 = {n for n, v in fin.items() if pd.notna(v) and v <= 3}
        trk = []
        cats = list(res["horses"][0].get("得点内訳", {}).keys()) + ["総合点", "最終確率"]
        for c in cats:
            key = (lambda h: h["得点内訳"][c]) if c not in ("総合点", "最終確率") else (lambda h: h["総合点"] if c == "総合点" else h["勝率"])
            best = [h["馬名"] for h in sorted(res["horses"], key=key, reverse=True)[:3]]
            trk.append({"race_id": rid, "date": res["race"]["date"][:10], "項目": c, "的中頭数": len(set(best) & top3)})
        tracking_rows.extend(trk)
        res["result"] = {"着順": sorted(fin, key=lambda n: fin[n] if pd.notna(fin[n]) else 99)[:5], "払戻": {f"{k[0]} {k[1]}": v for k, v in pm.items()}}
        dump(res, f)
    if not rows:
        print("精算できるレースはまだありません"); return
    pd.DataFrame(tracking_rows).to_csv(OUT_DIR / "category_tracking.csv", index=False)
    led = pd.DataFrame(rows)
    led.to_csv(OUT_DIR / "ledger.csv", index=False)
    perf = {"races": len(led), "honmei_win": float((led["honmei_fin"] == 1).mean()), "honmei_top3": float((led["honmei_fin"] <= 3).mean()),
            "logloss": float(led["logloss"].mean()), "brier": float(led["brier"].mean()), "by_set": {}}
    for k in ("的中率重視", "期待値重視", "バランス型", "高配当狙い型", "少点数型", "1点に絞る場合"):
        if f"{k}_cost" in led:
            c = led[f"{k}_cost"].sum(); r = led[f"{k}_return"].sum()
            eq = (led[f"{k}_return"] - led[f"{k}_cost"]).cumsum()
            perf["by_set"][k] = {"races": int((led[f"{k}_cost"] > 0).sum()), "hit_races": int((led[f"{k}_hit"] > 0).sum()),
                                 "cost": int(c), "return": int(r), "roi": round(r / c * 100, 1) if c else None,
                                 "max_drawdown": int((eq.cummax() - eq).max()) if len(eq) else 0}
    c = led[led["logloss_cond"].notna()]
    if len(c):                                        # 当日の条件を勝率にかけた場合との比較（マイナスなら条件込みの方が良い）
        x = (c["logloss_cond"] - c["logloss"]).to_numpy()
        perf["cond_check"] = {"races": len(c), "logloss": float(c["logloss"].mean()), "logloss_cond": float(c["logloss_cond"].mean()),
                              "diff": float(x.mean()), "diff_se": float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None}
    perf["odds_gap"] = {s: {"races": int(len(g)), "median_gap": float(np.exp(g["final_odds_gap"].median()) - 1)} for s, g in led.dropna(subset=["final_odds_gap"]).groupby("stage")}
    dump(perf, OUT_DIR / "performance.json", indent=1)
    print(json.dumps(perf, ensure_ascii=False, indent=1))


def cmd_race_filter(a):
    """レースを絞ったときの検証（条件は2023〜24で選び、2025〜26で確かめる）。先に holdout を実行しておく"""
    from kpa import holdout, race_filter
    ev, _ = holdout.build_predictions(_feat())
    ev.to_pickle(CACHE_DIR / "holdout_ev.pkl")
    holdout.bet_eval(ev, data.load_payouts(), "p_final").to_pickle(CACHE_DIR / "holdout_bets_final.pkl")
    race_filter.run()


def cmd_holdout(a):
    """学習〜2022 / 検証 2023〜2024 / テスト 2025〜2026 の完全分割バックテスト（out/holdout.json）"""
    from kpa import holdout
    holdout.run(_feat())


def cmd_site(a):
    from kpa import site
    site.build()


def cmd_cycle(a):
    cmd_settle(a)
    cmd_predict(a)
    cmd_site(a)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train")
    p = sub.add_parser("predict"); p.add_argument("--asof", nargs="*"); p.add_argument("--date")
    w = sub.add_parser("watch"); w.add_argument("--part", choices=["am", "pm"], required=True)
    sub.add_parser("settle"); sub.add_parser("site"); sub.add_parser("holdout"); sub.add_parser("race_filter")
    c = sub.add_parser("cycle"); c.add_argument("--asof", nargs="*", default=None); c.add_argument("--date")
    a = ap.parse_args()
    {"train": cmd_train, "predict": cmd_predict, "watch": cmd_watch, "settle": cmd_settle, "site": cmd_site, "cycle": cmd_cycle, "holdout": cmd_holdout, "race_filter": cmd_race_filter}[a.cmd](a)
