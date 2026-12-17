# -*- coding: utf-8 -*-
"""docs/（GitHub Pages）を作る。index.html は一覧と成績、race.html は各レースのレポート（①〜㉔）を表示する。"""
import json
import shutil
from pathlib import Path
from .config import OUT_DIR, SITE_DIR
from .jsonio import dump, clean

ASSETS = Path(__file__).resolve().parent.parent / "site"


def build():
    SITE_DIR.mkdir(parents=True, exist_ok=True)
    (SITE_DIR / "races").mkdir(exist_ok=True)
    races = []
    for f in sorted((OUT_DIR / "races").glob("*.json")):
        r = json.load(open(f, encoding="utf-8"))
        R = r["race"]
        top = sorted(r["horses"], key=lambda h: -h["勝率"])[:3]
        races.append({"id": R["race_id"], "date": str(R["date"])[:10], "venue": R.get("venue"), "no": R.get("race_no"),
                      "name": R.get("race_name"), "course": f"{R.get('surface','')}{int(R['distance']) if R.get('distance') else ''}",
                      "stage": r["status"]["段階"], "conf": r["confidence"]["レベル"], "skip": r["skip"],
                      "top": [{"mark": r["marks"].get(h["馬名"], ""), "name": h["馬名"], "p": h["勝率"], "num": h["馬番"]} for h in top],
                      "result": (r.get("result") or {}).get("着順") or r.get("actual_hidden"), "generated": r["status"]["分析日時"],
                      "post": R.get("post_time"), "live": r.get("live"), "cond": (r.get("day_cond") or {}).get("説明"),
                      "changed": [{"num": h["馬番"], "name": h["馬名"], "from": h["前の印"], "to": h["今の印"]} for h in ((r.get("update") or {}).get("馬") or []) if h["前の印"] != h["今の印"]] if r.get("live") else []})
        dump(r, SITE_DIR / "races" / f.name)
        md = f.with_suffix(".md")
        if md.exists():
            shutil.copy(md, SITE_DIR / "races" / md.name)
    meta = {"races": races}
    for name in ("walkforward.json", "performance.json"):
        p = OUT_DIR / name
        if p.exists():
            txt = p.read_text(encoding="utf-8").replace("NaN", "null")
            meta[name.split(".")[0]] = json.loads(txt)
    dump(meta, SITE_DIR / "data.json")
    for a in ("index.html", "race.html"):
        shutil.copy(ASSETS / a, SITE_DIR / a)
    (SITE_DIR / ".nojekyll").write_text("")
    print(f"site: {len(races)}レース → {SITE_DIR}")
