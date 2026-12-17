# -*- coding: utf-8 -*-
"""JRA公式の過去の含水率・クッション値（PDF）を取り込み cache/baba_history.csv を作る（検証と係数の推定用。リポジトリには入れない）
  pip install pdfplumber ; python tools/fetch_baba_history.py"""
import time,requests
os_dir='cache/baba_pdf'
import pdfplumber,glob,re,unicodedata,datetime as dt,pandas as pd,os
V=dict(sapporo='札幌',hakodate='函館',fukushima='福島',niigata='新潟',tokyo='東京',nakayama='中山',chukyo='中京',kyoto='京都',hanshin='阪神',kokura='小倉')
WD='月火水木金土日'
os.makedirs(os_dir,exist_ok=True)
for y in range(2020,dt.date.today().year+1):
    h=requests.get(f'https://www.jra.go.jp/keiba/baba/archive/{y}.html',timeout=30).content.decode('cp932','ignore')
    for u in sorted(set(re.findall(r'/keiba/baba/archive/[^"]*pdf',h))):
        o=f'{os_dir}/{y}_{os.path.basename(u)}'
        if not os.path.exists(o) or y==dt.date.today().year:
            open(o,'wb').write(requests.get('https://www.jra.go.jp'+u,timeout=30).content); time.sleep(.6)
rows=[];bad=[]
for f in sorted(glob.glob(os_dir+'/*.pdf')):
    b=os.path.basename(f)[:-4]; y=int(b[:4]); v=V[re.sub(r'\d','',b[5:])]
    try:
        with pdfplumber.open(f) as p: t='\n'.join((q.extract_text() or '') for q in p.pages)
    except Exception as e: bad.append((b,str(e)));continue
    t=unicodedata.normalize('NFKC',t); n0=len(rows); days=None; base=None; cur={}
    def flush():
        global cur
        for i,d in enumerate(days or []):
            r={'date':d,'venue':v}
            for k,a in cur.items():
                if len(a)==len(days): r[k]=a[i]
            if len(r)>2: rows.append(r)
        cur={}
    for ln in t.split('\n'):
        m=re.match(r'.*?(\d+)月\s*(\d+)日 ([月火水木金土日])曜日 (.*)',ln)
        if m:
            x=m.group(4); tail=re.findall(r'(?<![\d:])\d+\.\d(?![\d:])',x)
            r={'date':dt.date(y,int(m.group(1)),int(m.group(2))),'venue':v}
            if len(tail)==5: r.update(zip(('cushion','tg','t4','dg','d4'),map(float,tail)))
            elif len(tail)==4: r.update(zip(('tg','t4','dg','d4'),map(float,tail)))
            else: bad.append((b,ln))
            rows.append(r); continue
        m=re.search(r'\((\d{4})年\s*(\d+)月\s*(\d+)日',ln)
        if m: flush(); days=None; base=dt.date(*map(int,m.groups())); continue
        w=re.findall(r'([月火水木金土日])曜日',ln)
        if w and base:
            ds=[];d=base
            for c in w:
                while WD[d.weekday()]!=c: d+=dt.timedelta(1)
                ds.append(d); d+=dt.timedelta(1)
            days=ds; continue
        nums=[float(z) for z in re.findall(r'\d+\.\d',ln)]
        if not nums or not days: continue
        if 'クッション' in ln: cur['cushion']=nums
        elif 'ゴール前' in ln: sec='t' if '芝' in ln else 'd'; cur[sec+'g']=nums
        elif '4コーナー' in ln: cur[('t' if 't4' not in cur else 'd')+'4']=nums
    flush()
    if len(rows)==n0: bad.append((b,'0 rows'))
d=pd.DataFrame(rows); d['date']=pd.to_datetime(d['date']); d=d.drop_duplicates(['date','venue'],keep='last')
d.to_csv('cache/baba_history.csv',index=False); print(len(d)); print(d.groupby(d.date.dt.year).agg(['count','min','max'])[['cushion','tg','t4','dg','d4']].T.to_string()); print(bad[:20],len(bad))
