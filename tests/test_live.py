# -*- coding: utf-8 -*-
"""python -m unittest discover tests（通信はしない）"""
import datetime as dt
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bs4 import BeautifulSoup
from kpa import daycond, live

T = lambda h, m: dt.datetime(2026, 12, 13, h, m, tzinfo=live.JST)


def race(i, h, m):
    return {"id": i, "venue": "中山", "surface": "芝", "prep": False, "final": False, "post": T(h, m)}


def field():
    return pd.DataFrame({"race_id": "r", "um": [1, 2, 3], "odds": [2., 4., 8.], "popularity": [1., 2., 3.], "body_weight": np.nan, "bw_change": np.nan,
                         "going": np.nan, "spd_mean5": [1., 0., -1.], "wt_carried": [55., 56., 57.], "style_c1": [0., .5, 1.], "surface": "芝", "venue": "中山",
                         "post_time": "10:00"})


class Schedule(unittest.TestCase):
    def test_order(self):
        p = [race("a", 10, 0), race("b", 10, 20)]
        job = lambda now: live.next_job(p, now, T(0, 0), T(13, 5))[:2]
        self.assertEqual(job(T(9, 20))[0], "wait")
        self.assertEqual(job(T(9, 36)), ("prep", p[0])); p[0]["prep"] = True
        self.assertEqual(job(T(9, 53))[0], "wait")
        self.assertEqual(job(T(9, 55)), ("final", p[0])); p[0]["final"] = True
        self.assertEqual(job(T(9, 56)), ("prep", p[1]))
        self.assertEqual(job(T(10, 19))[0], "end")        # 発走直前になったら作り直さない

    def test_split(self):
        p = [race("a", 13, 5), race("b", 13, 10)]
        self.assertEqual(live.next_job(p, T(13, 0), T(0, 0), T(13, 5))[1]["id"], "a")
        self.assertEqual(live.next_job(p, T(13, 5), T(13, 5), T(23, 59))[1]["id"], "b")


class Patch(unittest.TestCase):
    def test_cancel_and_odds(self):
        f, ok = live.patch_field(field(), "r", {("tan", "1"): 3., ("tan", "3"): 1.5}, {"cancel": [2], "horses": {1: {"body_weight": 480., "bw_change": 2.}}, "going": "重"})
        self.assertTrue(ok); self.assertEqual(f["um"].tolist(), [1, 3]); self.assertEqual(f["popularity"].tolist(), [2., 1.])
        self.assertAlmostEqual(f["mkt"].sum(), 1); self.assertEqual(f["field_size"].iloc[0], 2); self.assertEqual(f["going"].iloc[0], "重")

    def test_missing_odds(self):
        f, ok = live.patch_field(field(), "r", {("tan", "1"): 3.}, {})
        self.assertFalse(ok); self.assertEqual(f["odds"].tolist(), [2., 4., 8.])

    def test_going(self):
        up = field().assign(going_heavy=0.)
        self.assertFalse(live.set_going(up, "中山", "芝", "稍重")); self.assertTrue(live.set_going(up, "中山", "芝", "重"))
        self.assertFalse(live.set_going(up, "中山", "芝", "不良")); self.assertFalse(live.set_going(up, "中山", "ダ", "良"))


class Parse(unittest.TestCase):
    def test_odds(self):
        self.assertEqual(live.parse_odds({"0102": ["1,234.5", "0", "1"], "0103": ["---.-", "", ""], "0301": ["0.0"]}, "umaren"), {("umaren", "1-2"): 1234.5})

    def test_shutuba(self):
        s = BeautifulSoup('<div class="RaceData01">10:05発走 / <span>芝1600m</span> / 天候:晴 <span class="Item03">/ 馬場:稍</span></div><table>'
                          '<tr class="HorseList"><td class="Umaban1">1</td><td class="Weight">480(+2)</td></tr>'
                          '<tr class="HorseList Cancel"><td class="Umaban2">2</td></tr></table>', "lxml")
        r = live.parse_shutuba(s)
        self.assertEqual((r["post_time"], r["going"], r["cancel"], r["horses"][1]["bw_change"]), ("10:05", "稍重", [2], 2.0))

    def test_baba(self):
        u = lambda t, x: f'<div class="unit"><div class="time">{t}</div>{x}</div>'
        c = '<div id="rcA" title="中山">' + u("12月13日（日曜）7時00分", '<div class="cushion">9.4</div>') + u("12月12日（土曜）7時30分", '<div class="cushion">9.6</div>') + "</div>"
        m = '<div id="rcA" title="中山">' + u("12月12日（土曜）6時00分", '<div class="turf"><span class="mg">11.1</span><span class="m4c">13.8</span></div><div class="dirt"><span class="mg">8.4</span><span class="m4c">10.9</span></div>') + "</div>"
        b = daycond.parse_baba(c, m, dt.date(2026, 12, 13))["中山"]
        self.assertEqual((b["cushion"], b["クッション値は当日"], b["d4"], b["含水率は当日"]), (9.4, True, 10.9, False))
        self.assertEqual(daycond.parse_baba(c, m, dt.date(2026, 12, 19)), {})       # 先週の値は使わない


class Cond(unittest.TestCase):
    coef = daycond.load_coef()

    def result(self, order):
        n = len(order)
        return pd.DataFrame({"race_id": "x", "um": range(1, n + 1), "fin": order, "mkt": 1 / n, "pos_pct_c4": [(o - 1) / (n - 1) for o in order]})

    def test_trend_direction(self):
        inner, outer = self.result(list(range(1, 11))), self.result(list(range(10, 0, -1)))
        a, b = (daycond.day_trend(x, "芝", self.coef) for x in (inner, outer))
        self.assertGreater(a["db_i"], 0); self.assertLess(b["db_i"], 0)
        base = {"D": .1, "E": .3, "F": .2, "G": .4, "H": .1}
        self.assertGreater(daycond.tilt(base, a, self.coef)["G"], daycond.tilt(base, b, self.coef)["G"])
        self.assertEqual(daycond.tilt(base, daycond.day_trend(None, "芝", self.coef), self.coef), base)

    def test_adjust(self):
        p = np.array([.5, .3, .2])
        none = {"馬場": None, "風": None, "傾向": daycond.day_trend(None, "芝", self.coef)}
        np.testing.assert_allclose(daycond.adjust(field(), p, none, self.coef)[0], p)        # 何も取れなければ動かさない
        q, _ = daycond.adjust(field(), p, {**none, "馬場": {"cushion": 11.}}, self.coef)
        self.assertAlmostEqual(q.sum(), 1); self.assertFalse(np.allclose(q, p))
        np.testing.assert_allclose(daycond.adjust(field().assign(surface="障"), p, {**none, "馬場": {"dg": 15., "d4": 15.}}, self.coef)[0], p)


if __name__ == "__main__":
    unittest.main()
