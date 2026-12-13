import csv,pickle,unicodedata,statistics as st
S='/workspace/zindi'
D=pickle.load(open(S+'/lm/val_logprobs_avgsc3h.pkl','rb'))
voc=D['vocab']; V=set(voc)
print('vocab',len(voc),repr(''.join(v if len(v)==1 else '['+v+']' for v in voc)))
it=[x for x in D['items'] if x['dur']>0][:800]
print('w2v_trames_par_s',round(st.median(x['lp'].shape[0]/x['dur'] for x in it),2))
rows=[]
for f in ('Train_reliable','Train_religious'):
    for r in csv.DictReader(open(S+'/data/'+f+'.csv',encoding='utf-8-sig')):
        t=r.get('transcription') or ''
        try: d=float(r['duration'])
        except: continue
        if t.strip() and d>0: rows.append((f,t,d))
print('clips',len(rows))
def cov(form):
    tot=miss=0
    for _,t,_ in rows[:3000]:
        for c in unicodedata.normalize(form,' '.join(t.split())):
            if c==' ': continue
            tot+=1; miss+= c not in V
    return miss/tot
form=min(('NFC','NFD'),key=cov); print('forme',form,'hors_vocab',round(cov(form),4))
sp='|' if '|' in V else ' '
def need(t):
    s=[(sp if c==' ' else c) for c in unicodedata.normalize(form,' '.join(t.split()))]
    s=[c for c in s if c in V]
    return len(s),len(s)+sum(1 for a,b in zip(s,s[1:]) if a==b)
for f in ('Train_reliable','Train_religious'):
    R=[(need(t),d) for g,t,d in rows if g==f]
    cps=sorted(n[0]/d for n,d in R)
    print(f,'n',len(R),'symboles_par_s med',round(cps[len(cps)//2],1),'p90',round(cps[int(.9*len(cps))],1),'p99',round(cps[int(.99*len(cps))],1))
    for ms in (20,40,60):
        fr=[int(d*1000/ms) for _,d in R]
        imp=sum(1 for (n,d),F in zip(R,fr) if n[1]>F)/len(R)
        tight=sum(1 for (n,d),F in zip(R,fr) if n[1]>0.8*F)/len(R)
        ratio=sorted(n[1]/max(F,1) for (n,d),F in zip(R,fr))
        print('  trame',ms,'ms impossible_pct',round(100*imp,2),'serre>80pct',round(100*tight,2),'besoin/trames med',round(ratio[len(ratio)//2],2),'p99',round(ratio[int(.99*len(ratio))],2))
