# -*- coding: utf-8 -*-
"""当日朝のタスク用：netkeiba のオッズ取得窓口から単勝オッズを取る（取れなければ何もしない）。
競馬最終のオッズ履歴は開催日の昼過ぎまで更新されないため、朝の予想更新だけこれを使う。"""
import json
import re
import time
import pandas as pd

URL = "https://race.netkeiba.com/api/api_get_jra_odds.html?race_id={rid}&type=1&action=init"


def _find_win_odds(obj):
    """JSON の中から {"01": ["5.1", "", "3"], ...} の形（馬番→[オッズ, …, 人気]）を探す"""
    if isinstance(obj, dict):
        keys = list(obj.keys())
        if keys and all(re.fullmatch(r"\d{1,2}", str(k)) for k in keys):
            vals = list(obj.values())
            if all(isinstance(v, (list, tuple)) and len(v) >= 1 for v in vals):
                out = {}
                for k, v in obj.items():
                    try:
                        o = float(str(v[0]).replace(",", ""))
                        pop = int(v[2]) if len(v) > 2 and str(v[2]).isdigit() else None
                        if o > 0:
                            out[int(k)] = (o, pop)
                    except Exception:
                        pass
                if out:
                    return out
        for v in obj.values():
            r = _find_win_odds(v)
            if r:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find_win_odds(v)
            if r:
                return r
    return None


def fetch(race_ids, interval=1.5):
    try:
        import requests
    except ImportError:
        return pd.DataFrame()
    rows = []
    for rid in race_ids:
        try:
            r = requests.get(URL.format(rid=rid), timeout=15, headers={"User-Agent": "Mozilla/5.0"})
            j = json.loads(r.text)
            od = _find_win_odds(j.get("data", j))
            for um, (o, pop) in (od or {}).items():
                rows.append({"race_id": str(rid), "um": um, "odds_live": o, "pop_live": pop})
        except Exception as e:
            print(f"  オッズ取得失敗 {rid}: {e}")
        time.sleep(interval)
    print(f"当日オッズ: {len(set(x['race_id'] for x in rows))}/{len(race_ids)}レース取得")
    return pd.DataFrame(rows)
