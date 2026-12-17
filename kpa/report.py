# -*- coding: utf-8 -*-
"""25章 ①〜㉔ と 26章（コピー用の買い目）を Markdown で出力する。"""
import pandas as pd


def _p(x):
    return "–" if x is None or (isinstance(x, float) and pd.isna(x)) else f"{x:.1%}"


def _n(x, f="{:.1f}"):
    return "–" if x is None or (isinstance(x, float) and pd.isna(x)) else f.format(x)


def _num(res, name):
    for h in res["horses"]:
        if h["馬名"] == name:
            return h["馬番"] if h["馬番"] is not None else "–"
    return "–"


def live_section(res):
    """5分前の更新の要点と、当日の条件"""
    L, v, u, c = [], res.get("live"), res.get("update"), res.get("day_cond")
    if v:
        L += ["## 発走5分前の更新", f"- 単勝オッズ：発走{v['発走の何分前']}分前（{v['オッズ取得']}）に取得、"
              + (f"オッズの発表時刻は {v['オッズ発表']}（発走{v['発表は発走の何分前']}分前）" if v["オッズ発表"] else "オッズの発表時刻は不明"),
              "- 印：" + "　".join(f"{s}{_num(res, n)} {n}" for s in ("◎", "○", "▲", "☆", "△", "注") for n, m in res["marks"].items() if m == s)]
    if v and u:
        ch = [h for h in u["馬"] if h["前の印"] != h["今の印"]]
        L += [f"- 前の予想（{u['前の予想']}）から印が変わった馬：" + ("、".join(f"{h['馬番']} {h['馬名']}（{h['前の印'] or '無印'}→{h['今の印'] or '無印'}）" for h in ch) or "なし")]
        if u["取消"]:
            L.append(f"- 取消・除外：{'、'.join(u['取消'])}")
        L += [f"- 期待値重視の買い目：追加 {'、'.join(u['増えた買い目']) or 'なし'} ／ 取りやめ {'、'.join(u['消えた買い目']) or 'なし'}", "",
              "| 馬番 | 馬名 | 印 | 単勝オッズ | 勝率 |", "|---|---|---|---|---|"]
        for h in sorted(u["馬"], key=lambda x: -x["今の勝率"]):
            L.append(f"| {h['馬番']} | {h['馬名']} | {h['前の印'] or '–'} → {h['今の印'] or '–'} | {_n(h['前のオッズ'])} → {_n(h['今のオッズ'])} | {_p(h['前の勝率'])} → {_p(h['今の勝率'])} |")
    if v:
        L.append("")
    if c:
        L += ["## 当日の条件（馬場・風・傾向）"] + [f"- {x}" for x in c["説明"]]
        hs = [h for h in res["horses"] if h.get("当日条件込み勝率（参考）") is not None]
        if hs:
            g = list(hs[0]["当日条件の効き"])
            L += ["", "| 馬番 | 馬名 | 勝率 | 条件込み勝率（参考） | " + " | ".join(g) + " |", "|---" * (4 + len(g)) + "|"]
            for h in sorted(hs, key=lambda x: -x["勝率"]):
                L.append(f"| {h['馬番'] or '–'} | {h['馬名']} | {_p(h['勝率'])} | {_p(h['当日条件込み勝率（参考）'])} | " + " | ".join(f"{(h['当日条件の効き'][k] - 1) * 100:+.1f}%" for k in g) + " |")
            L += ["", "> 条件ごとの数字は、その条件だけで勝率が何%増減するか（過去のレースから推定）。"
                  + ("勝率に反映している。" if c["勝率に反映"] else "過去の検証では確定オッズへの上乗せを確認できなかったため、印と買い目の勝率には使わず、当日の傾向は展開シナリオの確率にだけ反映している。")]
        L.append("")
    return L


def md(res, wf=None):
    R, S = res["race"], res["status"]
    L = []
    title = f"{R.get('date','')[:10]} {R.get('venue','')}{int(R['race_no']) if R.get('race_no') else ''}R {R.get('race_name','')}（{R.get('surface','')}{int(R['distance']) if R.get('distance') else ''}m）"
    L += [f"# {title}", ""]
    L += ["## ① 現時点の情報確定状況", f"- 分析日時：{S['分析日時']}", f"- 予想段階：**{S['段階']}**",
          f"- 確定情報：{'、'.join(S['確定']) or 'なし'}", f"- 未確定情報：{'、'.join(S['未確定']) or 'なし'}",
          f"- 取得できなかった情報：{'、'.join(S['未取得'])}", ""]
    L += live_section(res)
    T = res["trends"]
    L += ["## ② 過去データで重要な傾向TOP15", f"母集団：{T['母集団']}（" + " ／ ".join(f"{k} {v}" for k, v in T["期間"].items()) + "）", "",
          "| 傾向 | 成績 | 頭数 | 勝率 | 複勝率 | 方向 | 信頼度 | 該当馬 |", "|---|---|---|---|---|---|---|---|"]
    for t in T["top15"]:
        L.append(f"| {t['傾向']} | {t['成績']} | {t['頭数']} | {_p(t['勝率'])} | {_p(t['複勝率'])} | {t['方向']} | {t['信頼度']} | {'、'.join(t['該当馬']) or '–'} |")
    L += ["", "## ③ 全滅データ一覧", "| 条件 | 種類 | 頭数 | 成績 | 信頼度 | 偶然0の確率 | 長期でも全滅 | 該当馬 | 例外の可能性 |", "|---|---|---|---|---|---|---|---|---|"]
    for z in T["zenmetsu"]:
        L.append(f"| {z['条件']} | {z['種類']} | {z['頭数']} | {z['成績']} | {z['信頼度']} | {z['偶然0の確率']:.3f} | {'○' if z['長期でも全滅'] else '–'} | {'、'.join(z['該当馬']) or '–'} | {z['例外の可能性']} |")
    L += ["", "> 消去の妥当性：S・A だけを減点に使い、同じ原因の条件は1つしか数えない。過去の重賞で検証すると、全滅データに当てはまる馬の弱さは単勝オッズにほぼ織り込まれている（期待値の上乗せにはならない）。", ""]
    pen = T["penalty"]
    clear = [n for n, v in pen.items() if not v["conditions"]]
    strong = [n for n, v in pen.items() if v["penalty"] >= 0.6]
    weak = [n for n, v in pen.items() if 0 < v["penalty"] < 0.6]
    L += ["## ④ 全滅データ突破馬一覧", f"- 全滅データに該当しない馬：{'、'.join(clear) or 'なし'}",
          f"- 弱い減点のみ（B・C 中心）：{'、'.join(weak) or 'なし'}", f"- 強い減点条件に該当（S・A）：{'、'.join(strong) or 'なし'}",
          "- 未判定の馬：近走データが無い馬（新馬など）は前走条件が判定できない", ""]
    L += ["## ⑤ 全出走馬の総合評価ランキング", "| 順位 | 馬番 | 馬名 | 騎手 | 総合点 | 能力 | コース | 調教 | 展開 | 勝率 | 連対率 | 複勝率 | 適正単勝 | 実際の単勝 | 期待値 | 信頼度 | 採点モデル勝率 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    hs = sorted(res["horses"], key=lambda h: -h["勝率"])
    for i, h in enumerate(hs, 1):
        L.append(f"| {i} | {h['馬番'] or '–'} | {res['marks'].get(h['馬名'],'')}{h['馬名']} | {h['騎手']} | {h['総合点']:.1f} | {h['能力評価']:.1f} | {h['コース適性']:.1f} | {h['調教評価']} | {h['展開評価']:.1f} | {_p(h['勝率'])} | {_p(h['連対率'])} | {_p(h['複勝率'])} | {_n(h['適正単勝オッズ'])} | {_n(h['実際の単勝オッズ'])} | {_n(h['期待値'], '{:.2f}')} | {h['信頼度']} | {_p(h.get('採点モデル勝率'))} |")
    pts = res.get("score_points", {})
    L += ["", f"> 総合点は区分「{res.get('score_segment','')}」の配点（過去データで決めたもの）による相対評価で、勝率ではない。検証できない項目：{'、'.join(res['score_held'])}（中立で計算）。",
          "", "**この区分の配点**：" + "、".join(f"{k} {v}" for k, v in pts.items()), "", f"**勝率の出し方**：{res.get('prob_model','')}", ""]
    L += ["## ⑥ 全出走馬の詳細分析"]
    for h in hs:
        d = res["horses_detail"][h["馬名"]]
        L += [f"### {h['馬番'] or '–'} {h['馬名']}（{h['性齢']}・{h['騎手']}・{h['斤量']}kg・{h['脚質']}{('・父' + h['父']) if h.get('父') else ''}）",
              f"- 事実：{' ／ '.join(d['事実']) or '近走データなし'}", f"- 長所：{'、'.join(d['長所']) or '目立つ項目なし'}",
              f"- 短所：{'、'.join(d['短所']) or '目立つ項目なし'}", f"- 好走条件：{'、'.join(d['好走条件']) or '特になし（条件で大きく上がらない）'}",
              f"- 凡走条件：{'、'.join(d['凡走条件']) or '特になし'}", f"- 全滅データ：{'、'.join(d['全滅データ']) or '該当なし'}",
              f"- 最終評価：{res['marks'].get(h['馬名'],'無印')}　{h['分類']}（勝率 {_p(h['勝率'])}・複勝率 {_p(h['複勝率'])}）", ""]
    for k, v in res["rankings"].items():
        L.append(f"## {k}")
        if isinstance(v, str):
            L += [v, ""]; continue
        if not v:
            L += ["該当なし", ""]; continue
        L += [" ／ ".join(f"{i}. {x['馬名']}" + "".join(f" {kk} {(_p(vv) if isinstance(vv, float) and vv <= 1 else vv)}" for kk, vv in x.items() if kk != "馬名") for i, x in enumerate(v, 1)), ""]
    sim = res["simulation"]
    L += ["## ⑭ シミュレーション結果", f"- 実行回数：{sim['回数']:,}回（乱数シード {sim['乱数シード']}）", f"- 使用モデル：{sim['モデル']}", f"- 前提：{sim['前提']}",
          f"- 確率の整合性：勝率合計 {sim['check']['win_sum']:.1%}／連対率合計 {sim['check']['top2_sum']:.0%}／3着内率合計 {sim['check']['top3_sum']:.0%}"]
    sc = res["scenarios"]
    L += ["- 展開シナリオの確率（ペースは排他的、D〜H は重なりうる）：" + "、".join(f"{c} {v['名前']} {v['確率']:.0%}" for c, v in {**sc["pace"], **sc["overlay"]}.items()),
          f"- 前に行きそうな馬：{sc['前に行く馬の数']}頭", "", "| 馬名 | 1着 | 2着 | 3着 | 3着内 | 5着内 | 平均着順 | 最頻着順 |", "|---|---|---|---|---|---|---|---|"]
    for h in hs:
        dist = h["着順分布"]; tot = sum(dist) or 1
        L.append(f"| {h['馬名']} | {_p(h['勝率'])} | {_p(dist[1]/tot if len(dist)>1 else 0)} | {_p(dist[2]/tot if len(dist)>2 else 0)} | {_p(h['複勝率'])} | {_p(h['5着内率'])} | {h['平均着順']} | {h['最頻着順']} |")
    if wf:
        o = wf["overall"]; ch = wf["chosen"]
        L += ["", f"- モデルの精度（ウォークフォワード {min(wf['by_year'])}〜{max(wf['by_year'])}年・{o[ch]['races']}レース）：採用 {ch} の対数損失 {o[ch]['logloss']}（市場のみ {o['p_market']['logloss']}）、本命勝率 {o[ch]['honmei_win']:.1%}（1番人気 {o['p_market']['honmei_win']:.1%}）"]
    L += ["- 限界：回数を増やしても精度は上がらない。調教・パドックは入っていない。モデルは市場とほぼ同じ精度で、大きな優位性は確認できていない。", ""]
    L += ["### 展開別の上位5頭（15章）"]
    for c, v in sc["シナリオ別上位5頭"].items():
        L.append(f"- {c} {v['name']}（発生 {v['share']:.0%}）：" + "、".join(f"{x['name']}({x['p1']:.0%})" for x in v["top5"]))
    pm = sc["位置取り"]
    L += ["", "| 馬名 | " + " | ".join(k for k in pm if k != "馬名") + " | ゴール(平均着順) |", "|---" * (len(pm) + 1) + "|"]
    for i, n in enumerate(pm["馬名"]):
        hh = next(h for h in res["horses"] if h["馬名"] == n)
        L.append(f"| {n} | " + " | ".join(str(pm[k][i]) for k in pm if k != "馬名") + f" | {hh['平均着順']} |")
    L += ["", "## ⑮ 最終予想印"]
    order = ["◎", "○", "▲", "☆", "△", "注", "消"]
    for sym in order:
        ns = [n for n, m in res["marks"].items() if m == sym]
        if ns:
            L.append(f"- {sym}：" + "、".join(f"{_num(res, n)} {n}" for n in ns))
    L += ["- 消の馬も好走確率はゼロではない。", ""]
    pr = res["prediction"]
    L += ["## ⑯ 最終予想着順"] + [f"- {i}着：{_num(res, n)} {n} {res['marks'].get(n,'')}" for i, n in enumerate(pr["着順"], 1)]
    if pr["次点"]:
        L.append(f"- 次に発生確率が高い並び：{' → '.join(pr['次点'])}")
    L.append("")
    for key, title in (("的中率重視", "⑰ 的中率を重視した買い目"), ("期待値重視", "⑱ 期待値を重視した買い目")):
        s = res["bets"].get(key)
        L += [f"## {title}"]
        if not s or not s["tickets"]:
            L += ["基準を満たす買い目なし（オッズが無い・期待値が基準未満）", ""]; continue
        L += [f"{s['点数']}点・少なくとも1点的中 {_p(s['少なくとも1点的中'])}", "", "| 券種 | 組番 | 推定的中確率 | オッズ | 期待値 | 適正オッズ |", "|---|---|---|---|---|---|"]
        for t in s["tickets"]:
            L.append(f"| {t['券種']} | {t['組番']} | {_p(t['推定的中確率'])} | {_n(t['オッズ'])} | {_n(t['期待値'], '{:.2f}')} | {_n(t['適正オッズ'])} |")
        L.append("")
    L += ["> 期待値が1を超えても利益は保証されない。発売中のオッズは確定オッズではない。オッズの無い券種は期待値を出していない。", ""]
    L += ["## ⑲ 3連単の最有力パターンTOP10", "| 順位 | 組番 | 馬名 | 推定的中確率 |", "|---|---|---|---|"]
    for i, t in enumerate(res["combos"]["3連単TOP10"], 1):
        L.append(f"| {i} | {t['組番']} | {' → '.join(t['馬名'])} | {_p(t['推定的中確率'])} |")
    L += ["", "## ⑳ 馬券構成の比較", "| 型 | 点数 | 少なくとも1点的中 | 想定投資 | 平均期待値 | リスク |", "|---|---|---|---|---|---|"]
    for k, s in res["bets"].items():
        L.append(f"| {k} | {s['点数']} | {_p(s['少なくとも1点的中'])} | {s['想定投資'] or '–'}円 | {_n(s['平均期待値'], '{:.2f}')} | {s['リスク']} |")
    L += ["", "> 予算は事前に決めた娯楽費の範囲。損失を取り戻すための追加購入はしない。" + (" **十分な優位性が確認できないため、見送りも有力な選択肢。**" if res["skip"] else ""), ""]
    sens = res["sensitivity"]
    L += ["## ㉑ 予想が外れる最大の要因"]
    base = sens["table"]["基準"]
    for k, t in sens["table"].items():
        if k == "基準":
            continue
        ups = [n for n in t if t[n]["順位"] <= 3 and base[n]["順位"] > 3]
        if ups:
            L.append(f"- {k} → 浮上：{'、'.join(ups)}")
    L += ["", "## ㉒ 条件別の最終予想"]
    for k in ("良馬場", "道悪", "スローペース", "ハイペース", "外差し有利", "内枠有利"):
        t = sens["table"].get(k)
        if t:
            rk = sorted(t, key=lambda n: t[n]["順位"])
            hole = min((n for n in t if (next(h for h in res["horses"] if h["馬名"] == n)["人気"] or 99) >= 6), key=lambda n: t[n]["順位"], default="–")
            L.append(f"- {k}：本命 {rk[0]} ／ 対抗 {rk[1]} ／ 穴 {hole}")
    L += ["", "## ㉓ 最終結論"]
    best = hs[0]; axis = max(sens["top3_stability"], key=sens["top3_stability"].get)
    top3 = max(res["horses"], key=lambda h: h["複勝率"])
    hole = next((n for n, m in res["marks"].items() if m == "☆"), next((n for n, m in res["marks"].items() if m == "注"), "–"))
    danger = res["rankings"]["⑬ 危険な人気馬"]
    L += [f"- 最も勝つ可能性が高い馬：{best['馬名']}（{_p(best['勝率'])}）", f"- 最も信頼できる軸馬：{axis}（条件を変えても3着内に残る割合 {sens['top3_stability'][axis]:.0%}）",
          f"- 最も3着以内に入りやすい馬：{top3['馬名']}（{_p(top3['複勝率'])}）", f"- 最も期待できる穴馬：{hole}",
          f"- 最も危険な人気馬：{danger[0]['馬名'] if danger else '該当なし'}",
          f"- 最有力の3連単：{res['combos']['3連単TOP10'][0]['組番']}（{_p(res['combos']['3連単TOP10'][0]['推定的中確率'])}）",
          f"- 総合的な予想信頼度：{res['confidence']['レベル']}（{res['confidence']['根拠']}）",
          "- 最終的な見解：" + ("推定勝率の差が小さく、オッズに対する優位性も確認できない。買うなら少点数・娯楽費の範囲で。" if res["skip"] else "期待値が基準を超える買い目がある。ただし推定誤差は大きい。"), ""]
    L += ["## 独立監査（24章）", "| 項目 | 結果 | 判定 |", "|---|---|---|"] + [f"| {a['項目']} | {a['結果']} | {'問題なし' if a['問題なし'] else '要注意'} |" for a in res["audit"]] + [""]
    L += ["## ㉔ 出典・検証情報", "- データ：競馬最終（github.com/lancelotikiri-blip/keibasaisyuu）の ml_dataset（2015〜2025）、ledger（2026年の確定レース・出走予定・オッズ履歴・上がり3F・血統・払戻）。当日のオッズ・馬場状態・馬体重・結果は netkeiba、クッション値・含水率は JRA公式の馬場情報、風は Open-Meteo",
          "- 実行した分析：特徴量作成（発走前の情報のみ）、ウォークフォワード検証、条件付きロジット・勾配ブースティング・アンサンブル・市場スタッキングの比較、過去10年/直近5年の集計、全滅データ、展開シナリオ、モンテカルロ、感度分析、期待値計算、独立監査",
          "- 実行できなかった分析：調教・追い切り評価、パドック・返し馬、大口投票の検出、20年分の傾向（データは2015年から）、XGBoost・LightGBM・CatBoost（sklearn の勾配ブースティングで代替）", ""]
    L += ["---", "## 買い目（コピー用）", "```", "【最終予想印】"]
    for sym in ["◎", "○", "▲", "☆", "△"]:
        for n in [n for n, m in res["marks"].items() if m == sym]:
            L.append(f"{sym} {_num(res, n)} {n}")
    L += ["【最終予想着順】"] + [f"{i}着：{_num(res, n)} {n}" for i, n in enumerate(pr["着順"], 1)]
    for key in ("的中率重視", "期待値重視"):
        s = res["bets"].get(key)
        L.append(f"【{key}】")
        if not s:
            L.append("なし"); continue
        by = {}
        for t in s["tickets"]:
            by.setdefault(t["券種"], []).append(t["組番"])
        for k, v in by.items():
            L.append(f"{k}：" + " / ".join(v))
    one = res["bets"].get("1点に絞る場合", {}).get("tickets", [{}])[0]
    bal = res["bets"].get("バランス型", {}).get("tickets", [])
    hole_b = res["bets"].get("高配当狙い型", {}).get("tickets", [])
    L += ["【最有力の買い目】", " / ".join(f"{t['券種']} {t['組番']}" for t in bal) or "なし",
          "【穴狙いの買い目】", " / ".join(f"{t['券種']} {t['組番']}" for t in hole_b) or "なし",
          "【1点に絞るなら】", f"{one.get('券種','')} {one.get('組番','')}", "```"]
    return "\n".join(L)
