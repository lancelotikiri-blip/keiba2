# -*- coding: utf-8 -*-
"""当日の条件：クッション値・含水率（JRA公式）、風向・風速（Open-Meteo）、当日の芝・ダートの傾向（先に終わったレースの結果）。

過去の検証（tools/cond_eval.py）と当日の予想で、同じ関数から特徴量を作る。
検証では、確定オッズに上乗せできる効果はどの条件でも確認できなかった（README 参照）。そのため
  ・当日傾向 → 展開シナリオ（前残り・差し・内有利・外差し）の確率を動かす。動かす幅は過去レースから推定
  ・4条件すべてを使った勝率 → 『参考』として並べて出し、精算のたびに成績を記録する（config.COND_IN_PROB=True で本採用）
取れなかった条件は None のままにし、推測で埋めない。
"""
import datetime as dt
import json
import re
import numpy as np
import pandas as pd
from .config import MODEL_DIR, VENUES

JST = dt.timezone(dt.timedelta(hours=9))
COEF_FILE = MODEL_DIR / "daycond.json"
BABA_URL = "https://www.jra.go.jp/keiba/baba/{}.html"
WIND_URL = "https://api.open-meteo.com/v1/forecast"
LATLON = {"札幌": (43.077, 141.325), "函館": (41.783, 140.776), "福島": (37.765, 140.481), "新潟": (37.947, 139.187),
          "東京": (35.665, 139.485), "中山": (35.726, 139.961), "中京": (35.066, 136.990), "京都": (34.906, 135.725),
          "阪神": (34.780, 135.363), "小倉": (33.842, 130.873)}
VLIST = sorted(LATLON)
DIR16 = ["北", "北北東", "北東", "東北東", "東", "東南東", "南東", "南南東", "南", "南南西", "南西", "西南西", "西", "西北西", "北西", "北北西"]
BABA_KEYS = ("cushion", "tg", "t4", "dg", "d4")
SHRINK = 3                        # 当日傾向：レース数にこれを足して割る（少ないうちは0に寄せる）
GROUPS = {"当日傾向": ("A_",), "クッション値": ("B_",), "含水率": ("Ct_", "Cd_"), "風": ("D_",)}


# ---------------- 過去の検証と当日で共通の計算 ----------------
def race_residual(d):
    """1レースの結果が、市場の予想よりどれだけ内枠・前の馬に寄ったか（race_id ごとに i, f）。
    d: race_id, um, fin, mkt, pos_pct_c4（1行1頭、出走した全馬）"""
    n = d.groupby("race_id")["um"].transform("size")
    gate = ((d["um"] - 1) / (n - 1).clip(lower=1)).clip(0, 1) - .5
    res = (d["fin"] <= 3).astype(float) - (d["mkt"] * 3).clip(upper=.9)
    c4 = d["pos_pct_c4"].astype(float).clip(0, 1) - .5
    t = pd.DataFrame({"race_id": d["race_id"], "i": res * -gate * 2, "f": (res * -c4 * 2).fillna(0)})
    return t.groupby("race_id")[["i", "f"]].sum()


def add_features(d):
    """条件×馬の特徴量を付ける。d: race_id, um, style_c1, body_weight, surface, venue, db_i, db_f, cushion, tg, t4, dg, d4, ws, wd"""
    n = d.groupby("race_id")["um"].transform("size")
    gate = ((d["um"] - 1) / (n - 1).clip(lower=1)).clip(0, 1) - .5
    sty = (d["style_c1"].astype(float) - .5).fillna(0)
    bw = ((d["body_weight"].astype(float) - 470) / 30).clip(-3, 3).fillna(0)
    turf = d["surface"].astype(str).str[:1] == "芝"
    X = {"A_gate": -gate * d["db_i"].astype(float).fillna(0), "A_sty": -sty * d["db_f"].astype(float).fillna(0)}
    cz = ((d["cushion"].astype(float) - 9.4) / .8).where(turf).fillna(0)
    mt = (((d["tg"].astype(float) + d["t4"].astype(float)) / 2 - 12.5) / 2.5).where(turf).fillna(0)
    md = (((d["dg"].astype(float) + d["d4"].astype(float)) / 2 - 7) / 4).where(~turf).fillna(0)
    for k, v in (("sty", sty), ("gate", gate), ("bw", bw)):
        X["B_" + k] = cz * v; X["Ct_" + k] = mt * v; X["Cd_" + k] = md * v
    has = d["ws"].notna() & d["wd"].notna()
    ws = d["ws"].astype(float).where(has); th = np.deg2rad(d["wd"].astype(float).where(has))
    X["D_s"] = ((ws - 3) * sty).fillna(0); X["D_g"] = ((ws - 3) * gate).fillna(0)
    for v in VLIST:                                  # 直線の向きは場ごとに違うので、風向きの効き方は場ごとに推定する
        k = (d["venue"] == v).astype(float)
        X["D_u" + v] = (k * ws * np.sin(th) * sty).fillna(0); X["D_v" + v] = (k * ws * np.cos(th) * sty).fillna(0)
    return pd.DataFrame(X, index=d.index), gate, sty, bw, turf.astype(float)


# ---------------- 取得 ----------------
def _get(url, **kw):
    import requests
    r = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"}, **kw)
    r.raise_for_status()
    return r


def parse_baba(cushion_html, moist_html, today):
    """JRAの馬場情報 → {場: {cushion, tg, t4, dg, d4, 測定日, 当日}}。today までの最新の測定を使う"""
    from bs4 import BeautifulSoup
    out = {}

    def when(u):
        m = re.search(r"(\d+)月(\d+)日.*?(\d+)時(\d+)分", u.select_one(".time").get_text())
        mo, da, h, mi = map(int, m.groups())
        y = today.year - (1 if mo > today.month + 6 else 0) + (1 if mo < today.month - 6 else 0)
        return dt.datetime(y, mo, da, h, mi)

    def num(tag):
        m = re.search(r"\d+(?:\.\d+)?", tag.get_text()) if tag else None
        return float(m.group()) if m else None

    for html, kind in ((cushion_html, "c"), (moist_html, "m")):
        for box in BeautifulSoup(html, "lxml").select("div[id^=rc][title]"):
            v = next((x for x in VLIST if x in box["title"]), None)
            units = [(when(u), u) for u in box.select(".unit") if u.select_one(".time")]
            units = [x for x in units if x[0].date() <= today]
            if not v or not units:
                continue
            t, u = max(units, key=lambda x: x[0])
            if (today - t.date()).days > 3:          # 先週以前の値は使わない
                continue
            r = out.setdefault(v, {})
            if kind == "c":
                r["cushion"] = num(u.select_one(".cushion"))
                r["クッション値の測定"] = t.strftime("%m/%d %H:%M"); r["クッション値は当日"] = t.date() == today
            else:
                for s, k in (("turf", "t"), ("dirt", "d")):
                    r[k + "g"] = num(u.select_one(f".{s} .mg")); r[k + "4"] = num(u.select_one(f".{s} .m4c"))
                r["含水率の測定"] = t.strftime("%m/%d %H:%M"); r["含水率は当日"] = t.date() == today
    return out


def fetch_baba(today=None):
    today = today or dt.datetime.now(JST).date()
    try:
        pages = [_get(BABA_URL.format(n)).content.decode("cp932", "ignore") for n in ("_data_cushion", "_data_moist")]
        return parse_baba(*pages, today)
    except Exception as e:
        print(f"  クッション値・含水率を取得できません: {e}")
        return {}


def fetch_wind(venues, day):
    """{場: {時: {ws, wd, gust}}}。気象モデルの推定値で、競馬場での実測ではない"""
    venues = [v for v in venues if v in LATLON]
    if not venues:
        return {}
    try:
        j = _get(WIND_URL, params={"latitude": ",".join(str(LATLON[v][0]) for v in venues), "longitude": ",".join(str(LATLON[v][1]) for v in venues),
                                   "hourly": "wind_speed_10m,wind_direction_10m,wind_gusts_10m", "wind_speed_unit": "ms",
                                   "timezone": "Asia/Tokyo", "start_date": str(day), "end_date": str(day)}).json()
        out = {}
        for v, x in zip(venues, j if isinstance(j, list) else [j]):
            h = x["hourly"]
            out[v] = {int(t[11:13]): {"ws": a, "wd": b, "gust": c} for t, a, b, c in
                      zip(h["time"], h["wind_speed_10m"], h["wind_direction_10m"], h["wind_gusts_10m"]) if a is not None and b is not None}
        return out
    except Exception as e:
        print(f"  風を取得できません: {e}")
        return {}


# ---------------- 当日の予想への反映 ----------------
def load_coef():
    return json.loads(COEF_FILE.read_text(encoding="utf-8")) if COEF_FILE.exists() else None


def day_trend(results, surface, coef):
    """先に終わった同じ場・同じ芝ダのレース結果 → 当日傾向。results: 1行1頭（race_id, um, fin, mkt, pos_pct_c4）"""
    if results is None or not len(results) or coef is None or str(surface)[:1] not in coef["mean"]:   # 障害は対象外
        return {"レース数": 0, "db_i": 0.0, "db_f": 0.0}
    r = race_residual(results)
    m = coef["mean"][str(surface)[:1]]
    n = len(r)
    top = results[results["fin"] <= 3]
    size = results.groupby("race_id")["um"].transform("size")
    inner = ((results["um"] - 1) / (size - 1).clip(lower=1) < .5)[top.index]
    c4 = top["pos_pct_c4"].dropna()
    return {"レース数": n, "db_i": float((r["i"] - m["i"]).sum() / (n + SHRINK)), "db_f": float((r["f"] - m["f"]).sum() / (n + SHRINK)),
            "3着内の内枠側の割合": round(float(inner.mean()), 3), "3着内の4角位置の平均": round(float(c4.mean()), 3) if len(c4) else None}


def tilt(base_rates, trend, coef):
    """当日傾向で、展開シナリオ D〜H の基準の確率を動かす（傾きは過去レースのロジスティック回帰）"""
    if coef is None or not trend.get("レース数"):
        return dict(base_rates)
    out = dict(base_rates)
    for k, w in coef["scenario"].items():
        p = float(np.clip(base_rates[k], 1e-3, 1 - 1e-3))
        z = np.log(p / (1 - p)) + w["i"] * trend["db_i"] + w["f"] * trend["db_f"]
        out[k] = float(1 / (1 + np.exp(-z)))
    s = out["G"] + out["H"]
    if s > .95:                                       # 内有利と外差しは同時に起きない扱いなので合計を1未満に
        out["G"] *= .95 / s; out["H"] *= .95 / s
    return out


def adjust(field, p, cond, coef):
    """4条件をすべて使った勝率（参考）と、馬ごと・条件ごとの効き（倍率）"""
    d = field[["race_id", "um", "style_c1", "body_weight", "surface", "venue"]].copy()
    tr, baba, w = cond.get("傾向") or {}, cond.get("馬場") or {}, cond.get("風") or {}
    for k, v in {"db_i": tr.get("db_i", 0.0), "db_f": tr.get("db_f", 0.0), "ws": w.get("ws"), "wd": w.get("wd"),
                 **{k: baba.get(k) for k in BABA_KEYS}}.items():
        d[k] = np.nan if v is None else float(v)
    X = add_features(d)[0]
    if str(field["surface"].iloc[0])[:1] not in coef["mean"]:
        X = X * 0.0
    c = pd.Series(coef["coef"]).reindex(X.columns).fillna(0)
    Z = X * c
    s = Z.sum(axis=1).to_numpy()
    q = p * np.exp(s - s.max()); q = q / q.sum()
    parts = {}
    for g, pre in GROUPS.items():
        z = Z[[k for k in Z if k.startswith(pre)]].sum(axis=1).to_numpy()
        parts[g] = np.exp(z - np.log((p * np.exp(z)).sum()))
    return q, parts


def make(field, baba, wind, results, coef):
    """1レース分の条件をまとめる（取れないものは None）"""
    r = field.iloc[0]
    hr = pd.to_numeric(str(r.get("post_time"))[:2], errors="coerce")
    w = (wind.get(r["venue"]) or {}).get(int(hr)) if pd.notna(hr) else None
    return {"馬場": baba.get(r["venue"]), "風": w, "傾向": day_trend(results, r["surface"], coef)}


def describe(cond, surface, coef):
    """レポート用の文（事実だけ。取れないものは『未取得』）"""
    jump = str(surface)[:1] == "障"
    turf = str(surface)[:1] == "芝" or jump          # 障害は主に芝を走るので芝の値を見せる（予想には反映しない）
    b, w, t = cond.get("馬場") or {}, cond.get("風") or {}, cond.get("傾向") or {}
    L = []
    if b.get("cushion") is not None:
        L.append(f"クッション値（芝）：{b['cushion']}（{b['クッション値の測定']} 測定{'' if b['クッション値は当日'] else '・前日以前の値'}）" + ("" if turf else "　※ダートのこのレースには使わない"))
    else:
        L.append("クッション値：未取得")
    k = "t" if turf else "d"
    if b.get(k + "g") is not None:
        L.append(f"含水率（{'芝' if turf else 'ダート'}）：ゴール前 {b[k + 'g']}%・4コーナー {b[k + '4']}%（{b['含水率の測定']} 測定{'' if b['含水率は当日'] else '・前日以前の値'}）")
    else:
        L.append("含水率：未取得")
    if w:
        g = f"・最大瞬間 {w['gust']:.1f}m/s" if w.get("gust") is not None else ""
        L.append(f"風：{DIR16[int(w['wd'] / 22.5 + .5) % 16]}の風 {w['ws']:.1f}m/s{g}（発走時刻の気象モデルの推定値。競馬場での実測ではない）")
    else:
        L.append("風：未取得")
    n = t.get("レース数", 0)
    if jump:
        L.append("障害レースは検証の対象外なので、当日の条件は予想に反映していない")
    elif n:
        sc = (coef or {}).get("trend_sd", {}).get(str(surface)[:1], {"i": 1, "f": 1})
        def word(x, s, a, b_):
            return (a if x > 0 else b_) if abs(x) >= s else "大きな偏りなし"
        c4 = t.get("3着内の4角位置の平均")
        L.append(f"当日の{'芝' if turf else 'ダート'}の傾向（先に終わった{n}レース）：枠 {word(t['db_i'], sc['i'], '内寄り', '外寄り')}、脚質 {word(t['db_f'], sc['f'], '前寄り', '差し寄り')}"
                 f"（3着内の内枠側 {t['3着内の内枠側の割合']:.0%}" + (f"、3着内の4角位置 先頭から{c4:.0%}" if c4 is not None else "") + "）" + ("　※3レース未満なので参考程度" if n < 3 else ""))
    else:
        L.append(f"当日の{'芝' if turf else 'ダート'}の傾向：まだ終わったレースがない、または未取得")
    return L


def missing(cond, surface):
    b, t = cond.get("馬場") or {}, cond.get("傾向") or {}
    jump = str(surface)[:1] == "障"
    turf = str(surface)[:1] == "芝" or jump
    ok = {"クッション値": b.get("cushion") is not None or not turf, "含水率": b.get("tg" if turf else "dg") is not None,
          "風向・風速": bool(cond.get("風")), "当日の芝・ダートの傾向": bool(t.get("レース数")) or jump}
    return [k for k, v in ok.items() if not v]
