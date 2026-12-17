# -*- coding: utf-8 -*-
"""Open-Meteo の過去の風（2016年〜、10場、8〜18時）を cache/wind.pkl に保存（検証と係数の推定用）"""
import sys,os; sys.path.insert(0,os.getcwd())
from kpa.daycond import LATLON as V
import datetime as dt
import requests,pandas as pd,time
out=[]
for v,(a,b) in V.items():
    for y in range(2016,dt.date.today().year+1):
        for k in range(6):
            r=requests.get('https://archive-api.open-meteo.com/v1/archive',params=dict(latitude=a,longitude=b,start_date=f'{y}-01-01',end_date=min(f'{y}-12-31',str(dt.date.today()-dt.timedelta(6))),hourly='wind_speed_10m,wind_direction_10m,wind_gusts_10m',wind_speed_unit='ms',timezone='Asia/Tokyo'),timeout=60)
            if r.ok: break
            time.sleep(30)
        h=pd.DataFrame(r.json()['hourly']); h['venue']=v; h['time']=pd.to_datetime(h['time']); out.append(h[h.time.dt.hour.between(8,18)]); time.sleep(1)
    print(v,len(out),flush=True)
pd.concat(out).to_pickle('cache/wind.pkl')
