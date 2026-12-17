# -*- coding: utf-8 -*-
"""開催日の監視：発走25分前に下準備（馬場状態・馬体重・風・当日傾向）、発走5分前にオッズを取り直して予想を作り直す。

GitHub Actions の定時実行は数十分遅れることがあるので、レースごとに起動せず、1つの処理を開催中ずっと動かして時刻を待つ。
netkeiba のオッズには発表時刻（official_datetime）が付いているので、古いまま止まっていないかも記録する。
"""
import datetime as dt
import os
import re
import subprocess
import time
import numpy as np
import pandas as pd

JST = dt.timezone(dt.timedelta(hours=9))
BASE = "https://race.netkeiba.com"
ODDS_TYPES = ((1, "1", "tan"), (1, "2", "fuku"), (4, "4", "umaren"), (5, "5", "wide"), (7, "7", "sanrenpuku"))
PREP_MIN = 25                     # 下準備をする時刻（発走の何分前）
FINAL_MIN = 5.5                   # 最終オッズを取り始める時刻。取得に10秒ほどかかるので、ほぼ5分前の値になる
TOO_LATE_MIN = 1.0                # これより発走が近ければ作り直さない
STALE_MIN = 10                    # オッズの発表時刻がこれより古ければ、少し待って1回だけ取り直す
INTERVAL = 1.2                    # 取得の間隔（秒）
_last = [0.0]


def now_jst():
    return dt.datetime.now(JST)


def _get(url):
    import requests
    time.sleep(max(0.0, INTERVAL - (time.time() - _last[0])))
    try:
        r = requests.get(url, timeout=12, headers={"User-Agent": "Mozilla/5.0"})
    finally:
        _last[0] = time.time()
    r.raise_for_status()
    return r


def _soup(r):
    from bs4 import BeautifulSoup
    m = re.search(rb'charset=["\']?([\w-]+)', r.content[:3000])
    return BeautifulSoup(r.content.decode(m.group(1).decode() if m else "euc-jp", "ignore"), "lxml")


# ---------------- オッズ ----------------
def parse_odds(tbl, bet):
    out = {}
    for k, v in (tbl or {}).items():
        try:
            o = float(str(v[0]).replace(",", ""))
        except (TypeError, ValueError, IndexError):
            continue
        if o > 0:
            nums = [int(k[i:i + 2]) for i in range(0, len(k), 2)]
            out[(bet, "-".join(map(str, sorted(nums))))] = o
    return out


def fetch_odds(rid, types=ODDS_TYPES):
    """→ ({(券種, 組番): オッズ}, 発表時刻)。複勝・ワイドは下限"""
    m, official, cache = {}, None, {}
    for typ, key, bet in types:
        try:
            if typ not in cache:
                cache[typ] = _get(f"{BASE}/api/api_get_jra_odds.html?race_id={rid}&type={typ}&action=init").json()
            data = cache[typ].get("data") or {}
            if not isinstance(data, dict):
                continue
            m.update(parse_odds((data.get("odds") or {}).get(key), bet))
            if bet == "tan" and data.get("official_datetime"):
                official = dt.datetime.strptime(data["official_datetime"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=JST)
        except Exception as e:
            print(f"  {rid} {bet} のオッズを取得できません: {e}")
    return m, official


def fetch_final_odds(rid, post):
    """5分前の取得。発表時刻が古すぎるときは40秒待って1回だけ取り直す"""
    m, off = fetch_odds(rid)
    old = off is None or (now_jst() - off).total_seconds() > STALE_MIN * 60
    if old and (post - now_jst()).total_seconds() > 150:
        time.sleep(40)
        m2, off2 = fetch_odds(rid)
        if m2:
            m, off = m2, off2 or off
    return m, off


# ---------------- 出馬表（馬場状態・馬体重・取消・発走時刻） ----------------
def parse_shutuba(s):
    out = {"horses": {}, "cancel": []}
    d1 = s.select_one(".RaceData01")
    t = d1.get_text(" ", strip=True) if d1 else ""
    m = re.search(r"(\d{1,2}):(\d{2})\s*発走", t)
    if m:
        out["post_time"] = f"{int(m.group(1)):02d}:{m.group(2)}"
    g = re.search(r"馬場\s*:\s*(良|稍重?|重|不良?)", t)
    cand = [g.group(1)] if g else [x.get_text(strip=True).lstrip("/ 　") for x in (d1.select("span[class*=Item]") if d1 else [])]
    for x in cand:
        if re.fullmatch(r"良|稍重?|重|不良?", x):
            out["going"] = {"稍": "稍重", "不": "不良"}.get(x, x)
    for tr in s.select("tr.HorseList"):
        u = tr.select_one("td[class*=Umaban]")
        u = re.search(r"\d+", u.get_text()) if u else None
        if not u:
            continue
        um = int(u.group())
        if "Cancel" in (tr.get("class") or []):
            out["cancel"].append(um); continue
        w = tr.select_one("td[class*=Weight]")
        m = re.search(r"(\d{3})\s*(?:\(([+-]?\d+)\))?", w.get_text(" ", strip=True)) if w else None
        out["horses"][um] = {"body_weight": float(m.group(1)) if m else np.nan, "bw_change": float(m.group(2)) if m and m.group(2) else np.nan}
    return out


def fetch_shutuba(rid):
    try:
        return parse_shutuba(_soup(_get(f"{BASE}/race/shutuba.html?race_id={rid}")))
    except Exception as e:
        print(f"  {rid} の出馬表を取得できません: {e}")
        return {"horses": {}, "cancel": []}


# ---------------- 先に終わったレースの結果（当日傾向） ----------------
def parse_result(s, rid):
    """→ 1行1頭（race_id, um, fin, mkt, pos_pct_c4）。結果がまだなら空"""
    tbl = s.select_one("table.RaceTable01")
    if not tbl:
        return pd.DataFrame()
    col = {}
    for i, th in enumerate(tbl.select("thead th")):
        h = re.sub(r"\s+", "", th.get_text())
        for k in ("着順", "馬番", "単勝", "コーナー", "通過"):
            if h.startswith(k):
                col.setdefault("コーナー" if k == "通過" else k, i)
    if not {"着順", "馬番", "単勝"} <= set(col):
        return pd.DataFrame()
    rows = []
    for tr in tbl.select("tr.HorseList"):
        td = [x.get_text(" ", strip=True) for x in tr.find_all("td")]
        if len(td) <= max(col.values()) or not td[col["馬番"]].isdigit():
            continue
        fin, odds = td[col["着順"]], td[col["単勝"]].replace(",", "")
        if not re.fullmatch(r"\d+(\.\d+)?", odds):     # 取消・除外（オッズなし）は出走していない
            continue
        c = re.findall(r"\d+", td[col["コーナー"]]) if "コーナー" in col else []
        rows.append({"race_id": rid, "um": int(td[col["馬番"]]), "fin": float(fin) if fin.isdigit() else np.nan, "odds": float(odds), "c4": float(c[-1]) if c else np.nan})
    d = pd.DataFrame(rows)
    if not len(d) or d["fin"].notna().sum() < 3:
        return pd.DataFrame()
    q = 1 / d["odds"]
    d["mkt"] = q / q.sum()
    d["pos_pct_c4"] = (d["c4"] - 1) / max(len(d) - 1, 1)
    return d[["race_id", "um", "fin", "mkt", "pos_pct_c4"]]


class Results:
    """今日の結果をためる。同じレースは1度取れたら取り直さない"""
    def __init__(self):
        self.got = {}

    def before(self, plan, r, now):
        """r と同じ場・同じ芝ダで、先に発走して10分以上たったレースの結果"""
        for x in plan:
            if x["venue"] == r["venue"] and x["surface"] == r["surface"] and x["post"] < r["post"] \
                    and x["id"] not in self.got and (now - x["post"]).total_seconds() > 600:
                try:
                    d = parse_result(_soup(_get(f"{BASE}/race/result.html?race_id={x['id']}")), x["id"])
                    if len(d):
                        self.got[x["id"]] = d
                except Exception as e:
                    print(f"  {x['id']} の結果を取得できません: {e}")
        f = [self.got[x["id"]] for x in plan if x["id"] in self.got and x["venue"] == r["venue"] and x["surface"] == r["surface"] and x["post"] < r["post"]]
        return pd.concat(f, ignore_index=True) if f else pd.DataFrame()


# ---------------- 予想の元データの差し替え ----------------
def patch_field(df, rid, odds, sh):
    """特徴量の表のうち1レースを、今のオッズ・馬体重・取消に差し替える。オッズは全頭そろったときだけ使う"""
    f = df[df["race_id"] == rid].copy()
    if sh.get("cancel"):
        f = f[~f["um"].isin(sh["cancel"])]
    tan = {int(k[1]): v for k, v in odds.items() if k[0] == "tan"}
    new = f["um"].map(tan)
    live = len(f) > 1 and bool(new.notna().all())
    if live:
        f["odds"] = new
        f["popularity"] = new.rank(method="min")
    for c in ("body_weight", "bw_change"):
        v = f["um"].map({u: h.get(c) for u, h in sh.get("horses", {}).items()})
        f[c] = v.where(v.notna(), f[c])
    f["field_size"] = len(f)
    if sh.get("going"):
        f["going"] = f["going"].astype(object)
        f["going"] = sh["going"]
    q = (1 / f["odds"]).where(f["odds"] > 0)
    f["mkt"] = q / q.sum() if q.notna().all() else np.nan
    f["log_mkt"] = np.log(f["mkt"].clip(lower=1e-4))
    f["field_q"] = f["spd_mean5"].mean(); f["spd_rel_field"] = f["spd_mean5"] - f["field_q"]
    f["wt_diff"] = f["wt_carried"] - f["wt_carried"].mean()
    return f, live


def set_going(up, venue, surface, going):
    """出走予定の馬場状態を更新。道悪（重・不良）かどうかが変わったときだけ True（特徴量を作り直す）"""
    k = (up["venue"] == venue) & (up["surface"] == surface)
    if not going or not k.any():
        return False
    heavy = float(going in ("重", "不良"))
    changed = bool((up.loc[k, "going_heavy"] != heavy).any())
    up["going"] = up["going"].astype(object)         # 前日は全部空欄で数値の列になっているため
    up.loc[k, "going"] = going
    up.loc[k, "going_heavy"] = heavy
    return changed


def make_plan(up, day):
    p = []
    u = up[up["date"].dt.strftime("%Y-%m-%d") == str(day)]
    for rid, g in u.groupby("race_id"):
        m = re.match(r"(\d{1,2}):(\d{2})", str(g["post_time"].iloc[0]))
        if not m:
            print(f"  {rid}: 発走時刻が分からないため監視できません"); continue
        p.append({"id": rid, "venue": g["venue"].iloc[0], "surface": g["surface"].iloc[0], "prep": False, "final": False,
                  "post": dt.datetime(day.year, day.month, day.day, int(m.group(1)), int(m.group(2)), tzinfo=JST)})
    return sorted(p, key=lambda x: x["post"])


def retime(r, sh):
    """発走時刻の変更を反映"""
    if sh.get("post_time"):
        h, m = map(int, sh["post_time"].split(":"))
        r["post"] = r["post"].replace(hour=h, minute=m)


def next_job(plan, now, start, end):
    """今やるべき仕事。5分前の最終予想が先、下準備は後。担当は発走時刻が start より後〜end まで"""
    mins = lambda r: (r["post"] - now).total_seconds() / 60
    todo = [r for r in plan if not r["final"] and start < r["post"] <= end and mins(r) > TOO_LATE_MIN]
    fin = [r for r in todo if mins(r) <= FINAL_MIN]
    if fin:
        return "final", fin[0], 0
    soon = min((mins(r) - FINAL_MIN for r in todo), default=None)
    prep = [r for r in todo if not r["prep"] and mins(r) <= PREP_MIN]
    if prep and soon > 3:                             # 最終予想の直前には下準備（特徴量の作り直しに1分ほど）を始めない
        return "prep", prep[0], 0
    if soon is None:
        return "end", None, 0
    return "wait", None, max(1.0, min(soon * 60, 30.0))


def push(msg):
    """GitHub Actions 上でだけコミットして公開する。失敗しても監視は続ける"""
    if not os.environ.get("GITHUB_ACTIONS"):
        return
    sh = lambda *c: subprocess.run(["git", *c], capture_output=True, text=True, timeout=90)
    try:
        sh("add", "out", "docs")
        if sh("diff", "--cached", "--quiet").returncode == 0:
            return
        sh("commit", "-q", "-m", msg)
        for _ in range(3):
            sh("fetch", "-q", "origin", "main")
            if sh("rebase", "-q", "-X", "theirs", "origin/main").returncode != 0:
                sh("rebase", "--abort")
            if sh("push", "-q", "origin", "HEAD:main").returncode == 0:
                return
            time.sleep(4)
        print("  push できませんでした（次の更新でまとめて送ります）")
    except Exception as e:
        print(f"  push に失敗: {e}")


def watch(up, build_features, predict_one, build_site, start, end, day=None):
    """up: 出走予定。build_features(up)→特徴量の表。predict_one(df, rid, field, live)→予想を保存"""
    from . import daycond
    day = day or now_jst().date()
    plan = make_plan(up, day)
    mine = [r for r in plan if start < r["post"] <= end]
    print(f"監視: {len(mine)}/{len(plan)}レース（発走 {start:%H:%M}〜{end:%H:%M}）", flush=True)
    if not mine or all(r["post"] < now_jst() for r in mine):
        return 0
    venues = sorted({r["venue"] for r in plan})
    baba, wind, wind_at = daycond.fetch_baba(day), daycond.fetch_wind(venues, day), now_jst()
    df, res, snaps, done = build_features(up), Results(), {}, 0
    coef = daycond.load_coef()
    while True:
        job, r, wait = next_job(plan, now_jst(), start, end)
        if job == "end":
            break
        if job == "wait":
            time.sleep(wait); continue
        try:
            sh = fetch_shutuba(r["id"])
            retime(r, sh)
            if job == "prep":
                r["prep"] = True
                if set_going(up, r["venue"], r["surface"], sh.get("going")):
                    print(f"  {r['venue']} {r['surface']} の馬場が {sh['going']} に変わったので特徴量を作り直します", flush=True)
                    df = build_features(up)
                if (now_jst() - wind_at).total_seconds() > 1800:
                    wind = daycond.fetch_wind(venues, day) or wind; wind_at = now_jst()
                if not all((baba.get(v) or {}).get("クッション値は当日") for v in venues):
                    baba = daycond.fetch_baba(day) or baba
                res.before(plan, r, now_jst())
                o, off = fetch_odds(r["id"], ODDS_TYPES[:1])
                if o:
                    snaps[r["id"]] = [{"時点": "発走25分前", "取得": now_jst(), "発表": off, "tan": {k[1]: v for k, v in o.items()}}]
                continue
            if (r["post"] - now_jst()).total_seconds() / 60 > FINAL_MIN + 1:
                continue                              # 発走が遅れた。新しい時刻の5分前まで待つ
            results = res.before(plan, r, now_jst())
            odds, off = fetch_final_odds(r["id"], r["post"])
            t = now_jst()
            field, ok = patch_field(df, r["id"], odds, sh)
            r["final"] = True
            if not ok:
                print(f"  {r['id']}: 全頭の単勝オッズがそろわないので、前の予想のままにします", flush=True); continue
            snap = {"時点": "発走5分前", "取得": t, "発表": off, "tan": {k[1]: v for k, v in odds.items() if k[0] == "tan"}}
            predict_one(df, r["id"], field, {"odds_map": odds, "cond": daycond.make(field, baba, wind, results, coef), "final": True,
                                             "snaps": snaps.get(r["id"], []) + [snap], "post": r["post"]})
            done += 1
            build_site()
            push(f"update {now_jst():%F_%H%M} (5min {r['id']})")
            print(f"  {r['id']}: 発走{(r['post'] - t).total_seconds() / 60:.1f}分前のオッズで更新、公開まで{(now_jst() - t).total_seconds():.0f}秒", flush=True)
        except Exception as e:
            print(f"  {r['id']} の{job}に失敗: {e!r}", flush=True)
            if job == "final":                        # 最終予想は2回まで試す。下準備の失敗で最終予想は止めない
                r["tries"] = r.get("tries", 0) + 1
                r["final"] = r["tries"] >= 2
            else:
                r["prep"] = True
    print(f"監視終了: {done}レースを5分前のオッズで更新")
    return done
