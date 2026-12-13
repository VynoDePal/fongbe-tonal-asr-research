# Pseudo-etiquettes des clips JML non transcrits (aucun texte de reference) : candidats = N-best w2vjml_ext + KenLM AJ_5 (faisceau 32,
# 16 hypotheses distinctes) et sortie de production ; score = CTC w2v exact + a*KenLM + b*mots + wc1b*CTC 1B exact ;
# marge = ecart de score entre les deux premiers candidats. Ecrit les etiquettes par seuil de marge. Comptages seulement.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys,pickle,json,argparse,time,csv
import numpy as np,torch,torch.nn.functional as F
from multiprocessing import Pool
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import tokens,_distance
torch.set_num_threads(1)
ap=argparse.ArgumentParser()
ap.add_argument('--nbdir',required=True); ap.add_argument('--c1bdir',required=True); ap.add_argument('--csv',required=True); ap.add_argument('--outdir',required=True)
ap.add_argument('--shards',type=int,default=16); ap.add_argument('--procs',type=int,default=12)
ap.add_argument('--a',type=float,default=0.5); ap.add_argument('--b',type=float,default=0.0); ap.add_argument('--wc1b',type=float,default=0.75)
ap.add_argument('--margins',default='0,1,2,4')
A=ap.parse_args(); os.makedirs(A.outdir,exist_ok=True)
MS=[float(v) for v in A.margins.split(',')]
PATH={r['id']:r['audio_path'] for r in csv.DictReader(open(A.csv,encoding='utf-8'))}
ITEMS=[]; LP={}; SYM={}
def exact(lp64,texts):
    ids=[[SYM[c] for c in t if c in SYM] for t in texts]; n=len(ids); T,V=lp64.shape
    L=max(1,max(len(s) for s in ids)); tg=torch.zeros(n,L,dtype=torch.long)
    for j,s in enumerate(ids):
        if s: tg[j,:len(s)]=torch.tensor(s,dtype=torch.long)
    nll=F.ctc_loss(lp64[:,None,:].expand(T,n,V).contiguous(),tg,torch.full((n,),T,dtype=torch.long),torch.tensor([len(s) for s in ids],dtype=torch.long),blank=0,reduction='none',zero_infinity=False)
    v=(-nll).numpy(); return np.where(np.isfinite(v),v,-1e4)
def job(i):
    x=ITEMS[i]; C={}
    for h in x['hyps']: C[h['text']]=dict(ctc=h['ctc'],lmU=h['lmU'],nw=h['nw'])
    s=x.get('prod_score')
    if x['prod'] and s and x['prod'] not in C: C[x['prod']]=dict(ctc=s['ctc'],lmU=s['lmU'],nw=s['nw'])
    C={t:v for t,v in C.items() if t.strip()}
    if not C: return None
    texts=list(C); c1=exact(torch.log_softmax(torch.from_numpy(LP[x['id']].astype(np.float32)).double(),-1),texts)
    sc=np.array([C[t]['ctc']+A.a*C[t]['lmU']+A.b*C[t]['nw'] for t in texts])+A.wc1b*c1
    o=np.argsort(-sc); j=int(o[0]); m=float(sc[o[0]]-sc[o[1]]) if len(o)>1 else 99.0
    t=texts[j]; H=tokens(t,False); P=tokens(x['prod'],False) if x['prod'] else []
    k1=int(np.argmax(c1)); B=tokens(texts[k1],False); n=max(1,len(H))
    return dict(id=x['id'],speaker=x['speaker'],dur=float(x['dur']),ncand=len(texts),text=t,nsyl=len(H),margin=m,is_prod=(t==x['prod']),
        c1b_top=(k1==j),d_prod=_distance(H,P)/n,d_c1b=_distance(H,B)/n)
t0=time.time(); RES=[]
for k in range(A.shards):
    NB=pickle.load(open(A.nbdir+'/nb_%02d.pkl'%k,'rb')); D=pickle.load(open(A.c1bdir+'/lp_%02d.pkl'%k,'rb'))
    assert NB['vocab']==D['vocab']; assert [x['id'] for x in NB['items']]==[x['id'] for x in D['items']]
    SYM={s:i for i,s in enumerate(NB['vocab'])}; ITEMS=NB['items']; LP={x['id']:x['lp'] for x in D['items']}; del D,NB
    with Pool(A.procs) as p: rows=[r for r in p.map(job,range(len(ITEMS)),chunksize=8) if r]
    RES+=rows; ITEMS=[]; LP={}
    print('shard',k,len(rows),'%.0fs'%(time.time()-t0),flush=True)
def pct(v): return round(100*float(v.mean()),1) if len(v) else None
def mo(v): return round(float(v.mean()),4) if len(v) else None
mg=np.array([r['margin'] for r in RES]); du=np.array([r['dur'] for r in RES]); ns=np.array([r['nsyl'] for r in RES])
pr=np.array([r['is_prod'] for r in RES]); ct=np.array([r['c1b_top'] for r in RES]); dc=np.array([r['d_c1b'] for r in RES]); dp=np.array([r['d_prod'] for r in RES])
SUM=dict(clips=len(RES),heures=round(float(du.sum()/3600),1),production_choisie_pct=pct(pr),choix_aussi_prefere_c1b_pct=pct(ct),
    d_choix_vs_c1b_moy=mo(dc),d_choix_vs_production_moy=mo(dp),marge_mediane=round(float(np.median(mg)),3) if len(mg) else None,seuils={})
for m in MS:
    keep=(mg>=m)&(ns>=2)
    SUM['seuils']['marge>=%g'%m]=dict(clips=int(keep.sum()),heures=round(float(du[keep].sum()/3600),1),production_pct=pct(pr[keep]),
        choix_aussi_prefere_c1b_pct=pct(ct[keep]),d_choix_vs_c1b_moy=mo(dc[keep]))
    with open(A.outdir+'/labels_m%g.csv'%m,'w',encoding='utf-8',newline='') as f:
        w=csv.writer(f); w.writerow(['id','audio_path','transcription','duration','speaker_id'])
        for r,kp in zip(RES,keep):
            if kp: w.writerow([r['id'],PATH[r['id']],r['text'],'%.3f'%r['dur'],r['speaker']])
pickle.dump({'args':vars(A),'items':RES},open(A.outdir+'/sel_all.pkl','wb'))
json.dump(SUM,open(A.outdir+'/resume.json','w'),indent=1,ensure_ascii=False)
print('RESUME',json.dumps(SUM,ensure_ascii=False),flush=True)
print('FIN_SELECT %.0fs'%(time.time()-t0),flush=True)
