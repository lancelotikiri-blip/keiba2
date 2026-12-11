# -*- coding: utf-8 -*-
"""15章 印・17章 オッズ・23章 期待値・25章⑰〜⑳ 買い目。

的中確率はシミュレーションの着順から直接数える（組み合わせの重なりも、そのまま数えるので二重に足さない）。
期待値＝推定的中確率×オッズ。オッズが無い券種は期待値を『未取得』にする（推定で埋めない）。
"""
import itertools
import numpy as np
import pandas as pd
from .config import EV_BUY, MIN_PROB_EV, BUDGET_DEFAULT

BET_JA = {"tan": "単勝", "fuku": "複勝", "wide": "ワイド", "umaren": "馬連", "umatan": "馬単", "sanrenpuku": "3連複", "sanrentan": "3連単"}


def hit_mask(order, bet, combo):
    """combo は 0 始まりの馬インデックス"""
    t = order[:, :3]
    c = list(combo)
    if bet == "tan":
        return t[:, 0] == c[0]
    if bet == "fuku":
        return (t == c[0]).any(1)
    if bet == "umaren":
        return np.isin(t[:, :2], c).sum(1) == 2
    if bet == "umatan":
        return (t[:, 0] == c[0]) & (t[:, 1] == c[1])
    if bet == "wide":
        return np.isin(t, c).sum(1) == 2
    if bet == "sanrenpuku":
        return np.isin(t, c).sum(1) == 3
    if bet == "sanrentan":
        return (t[:, 0] == c[0]) & (t[:, 1] == c[1]) & (t[:, 2] == c[2])
    raise ValueError(bet)


def combo_key(bet, nums):
    if bet in ("umaren", "wide", "sanrenpuku"):
        return "-".join(str(x) for x in sorted(nums, key=lambda v: int(v) if str(v).isdigit() else 99))
    if bet in ("umatan", "sanrentan"):
        return ">".join(str(x) for x in nums) if bet == "sanrentan" else "-".join(str(x) for x in nums)
    return str(nums[0])


def make_marks(r):
    """r: 1行1頭（name, p1, p3, odds, ev, risers, zen）"""
    s = r.sort_values("p1", ascending=False)
    m = {}
    for sym, nm in zip(["◎", "○", "▲"], s["name"][:3]):
        m[nm] = sym
    rest = s[~s["name"].isin(m)]
    cand = rest[(rest["odds"] >= 10) & (rest["p1"] >= 0.03)].sort_values("ev", ascending=False)
    if len(cand) and cand["ev"].iloc[0] >= 0.9:
        m[cand["name"].iloc[0]] = "☆"
    rest = rest[~rest["name"].isin(m)]
    for nm in rest.sort_values("p3", ascending=False)["name"][:2]:
        m[nm] = "△"
    rest = rest[~rest["name"].isin(m)]
    if "riser" in rest and rest["riser"].any():
        m[rest[rest["riser"]].sort_values("p3", ascending=False)["name"].iloc[0]] = "注"
    rest = rest[~rest["name"].isin(m)]
    for nm in rest.sort_values("p3")["name"][: max(1, len(r) // 4)]:
        m[nm] = "消"
    return m


def classify(r):
    """23章の分類"""
    out = {}
    for _, h in r.iterrows():
        ab, mk, ev = h["p_ability"], h["p_market"], h["ev"]
        if pd.isna(mk):
            c = "オッズ未取得"
        elif ab >= 0.15 and 0.8 <= ab / max(mk, 1e-4) <= 1.25:
            c = "能力が高く、人気も妥当"
        elif mk >= 0.15 and ab / mk < 0.75:
            c = "能力のわりに過剰人気"
        elif ab / max(mk, 1e-4) >= 1.4 and ab >= 0.04:
            c = "人気以上に能力が高い"
        elif h.get("riser"):
            c = "展開次第で激走する穴馬"
        elif mk < 0.03 and ab < 0.03:
            c = "人気薄で根拠も乏しい"
        elif h["p3"] >= 0.35 and (ev or 0) < 0.85:
            c = "的中率重視では必要だが期待値は低い"
        elif (ev or 0) >= 1.1 and h["p1"] < 0.08:
            c = "期待値は高いが不確実性も大きい"
        else:
            c = "標準"
        out[h["name"]] = c
    return out


def ticket_set(order, nums, idx, tickets, odds_map):
    """tickets: [(bet, (i,j,..))]。少なくとも1点的中の確率・期待回収"""
    any_hit = np.zeros(order.shape[0], bool)
    rows = []
    for bet, combo in tickets:
        h = hit_mask(order, bet, combo)
        any_hit |= h
        key = combo_key(bet, [nums[i] for i in combo])
        o = odds_map.get((bet, key))
        p = float(h.mean())
        rows.append({"券種": BET_JA[bet], "bet": bet, "組番": key, "馬名": [idx[i] for i in combo], "推定的中確率": round(p, 4),
                     "オッズ": o, "期待値": round(p * o, 2) if o else None, "適正オッズ": round(1 / p, 1) if p > 0 else None})
    evs = [x["期待値"] for x in rows if x["期待値"] is not None]
    return {"tickets": rows, "点数": len(rows), "少なくとも1点的中": round(float(any_hit.mean()), 4),
            "平均期待値": round(float(np.mean(evs)), 2) if len(evs) == len(rows) and rows else None}


def build_sets(order, field, marks, odds_map, budget=BUDGET_DEFAULT):
    names = field["name"].tolist(); nums = field["um"].astype("Int64").astype(str).tolist()
    ix = {n: i for i, n in enumerate(names)}
    by = {}
    for n, m in marks.items():
        by.setdefault(m, []).append(ix[n])
    H = by.get("◎", [None])[0]; T = by.get("○", [None])[0]; N = by.get("▲", [None])[0]
    D = by.get("△", []); S = by.get("☆", []); C = by.get("注", [])
    himo = [x for x in [T, N] + D if x is not None]
    sets = {}
    if H is None:
        return sets
    sets["的中率重視"] = [("tan", (H,)), ("fuku", (H,))] + [("wide", (H, x)) for x in [T, N] if x is not None] \
        + [("umaren", (H, x)) for x in himo] + [("umatan", (H, x)) for x in [T, N] if x is not None] \
        + [("sanrenpuku", (H, a, b)) for a, b in itertools.combinations(himo, 2)] \
        + [("sanrentan", (H, a, b)) for a in [T, N] if a is not None for b in himo if b != a]
    # 期待値重視：オッズがある組み合わせを全部調べ、確率が十分あって期待値が基準以上のもの
    k = len(names)
    cand = []
    for bet, size in (("tan", 1), ("fuku", 1), ("wide", 2), ("umaren", 2), ("sanrenpuku", 3)):
        for combo in itertools.combinations(range(k), size):
            key = combo_key(bet, [nums[i] for i in combo])
            o = odds_map.get((bet, key))
            if not o:
                continue
            p = float(hit_mask(order[:20000], bet, combo).mean())
            if p >= MIN_PROB_EV and p * o >= EV_BUY:
                cand.append((p * o, bet, combo))
    cand.sort(reverse=True)
    sets["期待値重視"] = [(b, c) for _, b, c in cand[:8]]
    sets["バランス型"] = [("wide", (H, x)) for x in himo[:3]] + [("sanrenpuku", (H, a, b)) for a, b in itertools.combinations(himo[:3], 2)]
    hole = S + C
    sets["高配当狙い型"] = [("sanrenpuku", (H, s, x)) for s in hole for x in himo[:3] if x != s] + [("wide", (H, s)) for s in hole]
    sets["少点数型"] = [("umaren", (H, T))] if T is not None else []
    sets["少点数型"] += [("sanrenpuku", (H, T, N))] if T is not None and N is not None else []
    out = {k: ticket_set(order, nums, names, v, odds_map) for k, v in sets.items() if v}
    # 1点に絞るなら：的中確率と期待値のバランス（期待値が分かるものは期待値×確率の平方根、無ければ確率）
    one = []
    for bet, combo in sets["的中率重視"]:
        p = float(hit_mask(order, bet, combo).mean())
        o = odds_map.get((bet, combo_key(bet, [nums[i] for i in combo])))
        one.append(((p * o) * np.sqrt(p) if o else p * 0.8 * np.sqrt(p), bet, combo))
    one.sort(reverse=True)
    out["1点に絞る場合"] = ticket_set(order, nums, names, [one[0][1:]], odds_map)
    # 予算配分（娯楽費の範囲。損失を取り返す追加購入はしない）
    for k, s in out.items():
        n = s["点数"]
        s["想定投資"] = int(min(budget, n * 100)) if budget else None
        s["リスク"] = ("高（的中率が低い）" if s["少なくとも1点的中"] < 0.15 else "中" if s["少なくとも1点的中"] < 0.4 else "低（ただし配当は低め）")
    return out


def combo_tables(order, field, odds_map, top=10):
    names = field["name"].tolist(); nums = field["um"].astype("Int64").astype(str).tolist()
    n = order.shape[0]
    t3 = pd.Series([tuple(x) for x in order[:, :3].tolist()]).value_counts().head(top)
    tri = [{"組番": ">".join(nums[i] for i in c), "馬名": [names[i] for i in c], "推定的中確率": round(v / n, 4)} for c, v in t3.items()]
    q = pd.Series([tuple(sorted(x)) for x in order[:, :2].tolist()]).value_counts().head(top)
    quin = []
    for c, v in q.items():
        key = combo_key("umaren", [nums[i] for i in c]); o = odds_map.get(("umaren", key))
        quin.append({"組番": key, "馬名": [names[i] for i in c], "推定的中確率": round(v / n, 4), "オッズ": o, "期待値": round(v / n * o, 2) if o else None})
    t = pd.Series([tuple(sorted(x)) for x in order[:, :3].tolist()]).value_counts().head(top)
    trio = []
    for c, v in t.items():
        key = combo_key("sanrenpuku", [nums[i] for i in c]); o = odds_map.get(("sanrenpuku", key))
        trio.append({"組番": key, "馬名": [names[i] for i in c], "推定的中確率": round(v / n, 4), "オッズ": o, "期待値": round(v / n * o, 2) if o else None})
    return {"3連単TOP10": tri, "馬連TOP10": quin, "3連複TOP10": trio}
