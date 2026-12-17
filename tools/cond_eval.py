# -*- coding: utf-8 -*-
"""使い方: python tools/cond_eval.py（検証） / python tools/cond_eval.py --fit（係数の保存）。先に run.py train と tools/fetch_*_history.py
当日の条件(当日傾向・クッション値・含水率・風)は、確定オッズに織り込まれていない情報を持つか。
【結果を見る前に決めた条件】
 群: A当日傾向 / Bクッション値 / C含水率 / D風 / E全部 の5つだけ。特徴量・正則化はこの版で固定。
 各年Yは Y年より前だけで学習。比較相手は 市場+脚質・枠・馬体重の主効果(同じデータ・同じ実行)。
 採用: 2023〜24年の勝ち馬の対数損失の差の95%範囲(開催日単位の再抽出)が0未満、かつ両年とも改善、
       かつ採点期間2025〜26年でも差が0未満。満たさない群は確率に入れず、表示だけにする。
"""
import sys,os,json,warnings,numpy as np,pandas as pd
sys.path.insert(0,os.getcwd()); warnings.filterwarnings('ignore')
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from kpa.models import complete_races
from kpa import daycond
d=pd.read_pickle('cache/features.pkl'); d=d[(d.year>=2016)&(d.is_jump==0)]
n0=d.race_id.nunique()
d=complete_races(d).sort_values(['date','race_id','um']).reset_index(drop=True); print('レース',n0,'→',d.race_id.nunique())
d['date']=pd.to_datetime(d.date); d['rno']=d.race_id.str[-2:].astype(int)
r=d.groupby('race_id').agg(date=('date','first'),venue=('venue','first'),surface=('surface','first'),rno=('rno','first'),year=('year','first')).join(daycond.race_residual(d))
for c in 'if':                                      # ふだんの平均は前年までの値で引く
    r[c+'x']=0.
    for y in sorted(r.year.unique()):
        past=r[r.year<y] if y>2016 else r[r.year==y]
        k=r.year==y; r.loc[k,c+'x']=r.loc[k,c]-r.loc[k,'surface'].map(past.groupby('surface')[c].mean())
r=r.sort_values(['date','venue','surface','rno']); g=r.groupby(['date','venue','surface']); r['db_n']=g.cumcount()
for c in 'if': r['db_'+c]=(g[c+'x'].cumsum()-r[c+'x'])/(r.db_n+daycond.SHRINK)
d=d.join(r[['db_n','db_i','db_f']],on='race_id')
d=d.merge(pd.read_csv('cache/baba_history.csv',parse_dates=['date']),on=['date','venue'],how='left')
w=pd.read_pickle('cache/wind.pkl'); w['date']=w.time.dt.normalize(); w['hr']=w.time.dt.hour
d['hr']=pd.to_numeric(d.post_time.astype(str).str[:2],errors='coerce').clip(8,18)
d=d.merge(w.rename(columns={'wind_speed_10m':'ws','wind_direction_10m':'wd'})[['date','hr','venue','ws','wd']],on=['date','hr','venue'],how='left')
X0,gate,sty,bw,turf=daycond.add_features(d)
d=pd.concat([d.drop(columns=[c for c in ('gate','sty','bw') if c in d]),X0],axis=1)
d['gate'],d['sty'],d['bw'],d['turf']=gate,sty,bw,turf
for c in ('sty','gate','bw'): d[c+'_t']=d[c]*d.turf
BASE=['log_mkt','sty','gate','bw','sty_t','gate_t','bw_t']
G={'A 当日傾向':[c for c in d if c.startswith('A_')],'B クッション値':[c for c in d if c.startswith('B_')],'C 含水率':[c for c in d if c[:3] in('Ct_','Cd_')],'D 風':[c for c in d if c.startswith('D_')]}
G['E 全部']=sum(G.values(),[])
y=(d.fin==1).to_numpy(float); rid=d.race_id.to_numpy(); st=np.r_[0,np.flatnonzero(rid[1:]!=rid[:-1])+1]; ln=np.diff(np.r_[st,len(d)]); ry=d.year.to_numpy()[st]; rday=d.date.to_numpy()[st]
def sub(m): return np.repeat(m,ln)
def nll(X,w,s,l): 
    z=X@w; mx=np.maximum.reduceat(z,s); e=np.exp(z-np.repeat(mx,l)); den=np.add.reduceat(e,s); return z,mx+np.log(den),e/np.repeat(den,l)
def fit(X,yy,l,pen):
    s=np.r_[0,np.cumsum(l)[:-1]]
    def f(w):
        z,lse,p=nll(X,w,s,l); return -(z@yy)+lse.sum()+pen@(w*w),-(X.T@(yy-p))+2*pen*w
    return minimize(f,np.r_[1,np.zeros(X.shape[1]-1)],jac=True,method='L-BFGS-B').x
def run(cols):
    L=np.full(len(st),np.nan); W=None; X=d[cols].to_numpy(float); sd=X.std(0); sd[0]=1; X=X/sd
    pen=np.array([.01]*len(BASE)+[20.]*(len(cols)-len(BASE)))
    for Y in range(2021,2027):
        tr=ry<Y; te=ry==Y
        W=fit(X[sub(tr)],y[sub(tr)],ln[tr],pen); l=ln[te]; s=np.r_[0,np.cumsum(l)[:-1]]
        z,lse,p=nll(X[sub(te)],W,s,l); L[te]=lse-np.add.reduceat(z*y[sub(te)],s)
    return L,dict(zip(cols,W/sd))
B,wb=run(BASE); print('比較相手の対数損失',{Y:round(B[ry==Y].mean(),4) for Y in range(2021,2027)})
rng=np.random.default_rng(1)
def ci(x,day):
    q=pd.DataFrame({'x':x,'d':day}).groupby('d').x.agg(['sum','size']).to_numpy(); idx=rng.integers(0,len(q),(2000,len(q))); b=q[idx,0].sum(1)/q[idx,1].sum(1); return np.percentile(b,[2.5,97.5])
for k,c in ({} if '--fit' in sys.argv else G).items():
    L,W=run(BASE+c); D=L-B; sel=(ry==2023)|(ry==2024); te=ry>=2025
    print(f'{k}: 年別', {Y:round(D[ry==Y].mean()*1000,2) for Y in range(2021,2027)}, f'| 2023-24 {D[sel].mean()*1000:.2f} 95%[{ci(D[sel],rday[sel])[0]*1000:.2f},{ci(D[sel],rday[sel])[1]*1000:.2f}] | 2025-26 {D[te].mean()*1000:.2f} [{ci(D[te],rday[te])[0]*1000:.2f},{ci(D[te],rday[te])[1]*1000:.2f}] (単位 0.001)')
    if len(c)<10: print('   係数',{a:round(W[a],3) for a in c})

if '--fit' in sys.argv:                              # 当日の予想で使う係数を全期間で推定して models/daycond.json に保存
    cols=BASE+G['E 全部']; X=d[cols].to_numpy(float); sd=X.std(0); sd[0]=1
    W=fit(X/sd,y,ln,np.array([.01]*len(BASE)+[20.]*(len(cols)-len(BASE))))/sd
    win=d[d.fin==1].set_index('race_id'); q=(win.db_n>0)&win.wk_rel.notna()&win.pos_pct_c4.notna()
    win=win[q]; ev={'E':win.pos_pct_c4<=.15,'F':win.pos_pct_c4>=.5,'D':(win.pos_pct_c1-win.pos_pct_c4)>=.3,'G':win.wk_rel<=.375,'H':(win.wk_rel>=.75)&(win.pos_pct_c4>=.4)}
    sc={}
    for k,e in ev.items():
        m=LogisticRegression(C=1.).fit(win[['db_i','db_f']].to_numpy(),e.astype(int)); sc[k]={'i':round(float(m.coef_[0][0]),4),'f':round(float(m.coef_[0][1]),4)}
    out={'coef':{c:round(float(v),5) for c,v in zip(cols,W) if c not in BASE},'scenario':sc,
         'mean':{s:{c:round(float(v[c].mean()),5) for c in 'if'} for s,v in r.groupby('surface')},
         'trend_sd':{s:{c:round(float(v['db_'+c].std()),4) for c in 'if'} for s,v in r[r.db_n>0].groupby('surface')},
         'races':int(len(st)),'until':str(d.date.max())[:10]}
    json.dump(out,open('models/daycond.json','w',encoding='utf-8'),ensure_ascii=False,indent=1); print(json.dumps({k:out[k] for k in('scenario','mean','trend_sd')},ensure_ascii=False))
