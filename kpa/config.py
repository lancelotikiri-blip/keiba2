# -*- coding: utf-8 -*-
"""設定。データは「競馬最終」(lancelotikiri-blip/keibasaisyuu) のリポジトリをそのまま読む。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# 競馬最終のチェックアウト先（GitHub Actions では ./source に clone する）
SOURCE_DIR = Path(os.environ.get("KEIBA_SOURCE", ROOT / "source"))
OUT_DIR = ROOT / "out"            # 予想・レポート・検証結果（JSON / Markdown）
SITE_DIR = ROOT / "docs"          # GitHub Pages
CACHE_DIR = ROOT / "cache"        # 特徴量（大きいのでリポジトリに入れない）
MODEL_DIR = ROOT / "models"       # 学習済みモデル（小さいのでリポジトリに入れる）

SEED = 20261227
N_SIM = 100_000                   # 21章: モンテカルロ回数
PLACE_TAU = 0.8                   # 2着以下の温度。2023〜2025年2,500レースで3着内率の対数損失が最小（1.0だと人気馬の3着内率が過大）
WALK_YEARS = list(range(2019, 2026))   # 20章: ウォークフォワードの評価年
TREND_SPAN = 10                   # 6章: 主分析 10年
TREND_SPAN_LONG = 20              # 6章: 補助 20年（データは2015年からなので実際は最大11年）
TREND_RECENT = 5                  # 6章: 直近5年

# 18章: 初期配点（合計100）。検証で変えたら out/score_weights.json に理由と一緒に保存される
SCORE_WEIGHTS = {
    "基礎能力・対戦相手の質": 20, "コース適性": 15, "近走のレース内容": 12, "展開適性・位置取り": 12,
    "調教・仕上がり": 10, "枠順・距離ロス": 7, "疲労・ローテーション": 7, "騎手・厩舎": 5,
    "当日の馬場適性": 5, "過去統計への適合度": 4, "血統適性": 3,
}

# 23章・25章⑳: 馬券
BUDGET_DEFAULT = 3000             # 1レースの娯楽費の上限（円）。0 なら金額を出さない
EV_BUY = 1.10                     # 期待値重視の基準（推定的中確率×オッズ）
MIN_PROB_EV = 0.02                # これ未満の確率の買い目は期待値が高くても採らない（推定誤差が大きいため）

# 当日の条件（クッション値・含水率・風・当日傾向）を勝率に直接かけるか。
# 検証（tools/cond_eval.py）では確定オッズへの上乗せを確認できなかったので False（参考値として並べて記録する）
COND_IN_PROB = False

# 競馬場の構造（8章）。公式コース情報にもとづく大まかな区分
SHORT_STRAIGHT = {"中山", "阪神内", "京都内", "福島", "小倉", "函館", "札幌"}   # 直線が短い・小回り
SLOPE = {"中山", "阪神", "中京", "東京"}                                          # ゴール前に坂
RIGHT_HAND = {"中山", "阪神", "京都", "福島", "小倉", "函館", "札幌"}
VENUES = {"01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京", "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉"}
