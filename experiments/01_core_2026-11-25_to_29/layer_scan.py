# Couches internes de w2v-BERT sans entrainement : tete CTC sur couches intermediaires, agregation des M dernieres couches
# (Wullach 2022), relachement de confiance, et pouvoir discriminant de chaque configuration sur les alternatives a une
# edition du N-best KenLM (AUC meilleure vs pire selon la reference), notamment les tons.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys, pickle, math, json, random, collections, time, argparse
import numpy as np
from multiprocessing import Pool
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
import torch, torch.nn.functional as F
torch.set_num_threads(1)
from score import tokens, _distance, _base_tone
ap=argparse.ArgumentParser()
ap.add_argument('--pkl',required=True); ap.add_argument('--split',required=True,choices=['val','train'])
ap.add_argument('--tag',required=True); ap.add_argument('--outdir',required=True)
ap.add_argument('--lm',default=S+'/lm/A_5.bin'); ap.add_argument('--uni',default=S+'/lm/A.unigrams.txt')
ap.add_argument('--alphas',default='0.3,0.5,0.7'); ap.add_argument('--beta',type=float,default=0.5)
ap.add_argument('--nbest-alpha',type=float,default=0.5); ap.add_argument('--procs',type=int,default=14); ap.add_argument('--write-top',type=int,default=0); ap.add_argument('--auc-only',action='store_true')
A=ap.parse_args()
ALPHAS=[float(v) for v in A.alphas.split(',')]
D=pickle.load(open(A.pkl,'rb')); voc=D['vocab']; ALL=D['items']; del D
SYM={s:i for i,s in enumerate(voc)}; LABELS=['']+voc[1:]
LAY=sorted(ALL[0]['lp'].keys()); TOP=LAY[-1]; DESC=sorted(LAY,reverse=True)
if A.split=='val':
    rg=random.Random(0); gi=[k for k,x in enumerate(ALL) if x['group']=='general']; ri=[k for k,x in enumerate(ALL) if x['group']=='religieux']
    IDX=rg.sample(gi,700)+rg.sample(ri,300)
else: IDX=list(range(len(ALL)))
CFG=collections.OrderedDict()
for L in LAY:
    if L>=12: CFG['L%d'%L]=([L],'geo',1.0)
for M in (2,3,4,6): CFG['moy%d'%M]=(DESC[:M],'geo',1.0)
CFG['moyp3']=(DESC[:3],'ari',1.0)
CFG['L%d_T1.5'%TOP]=([TOP],'geo',1.5)
CFG['moy3_T1.5']=(DESC[:3],'geo',1.5)
BASE='L%d'%TOP
def lsm(x):
    mx=x.max(-1,keepdims=True); return x-mx-np.log(np.exp(x-mx).sum(-1,keepdims=True))
def build(lpd,c):
    ls,mode,T=CFG[c]
    X=np.stack([lpd[l].astype(np.float32) for l in ls])
    y=X.mean(0) if mode=='geo' else np.log(np.exp(X).mean(0)+1e-30)
    return lsm(y/T).astype(np.float32)
def norm(t): return ' '.join(t.split())
def greedy(lp):
    s=[];prev=-1
    for i in lp.argmax(-1).tolist():
        if i!=prev and i!=0: s.append(voc[i])
        prev=i
    return norm(''.join(s))
def exact_logp(lp64,texts):
    ids=[[SYM[c] for c in t if c in SYM] for t in texts]; n=len(ids); T,V=lp64.shape
    L=max(1,max(len(s) for s in ids)); tg=torch.zeros(n,L,dtype=torch.long)
    for j,s in enumerate(ids):
        if s: tg[j,:len(s)]=torch.tensor(s,dtype=torch.long)
    nll=F.ctc_loss(lp64[:,None,:].expand(T,n,V).contiguous(),tg,torch.full((n,),T,dtype=torch.long),torch.tensor([len(s) for s in ids],dtype=torch.long),blank=0,reduction='none',zero_infinity=False)
    return (-nll).numpy()
def align(r,h):
    n,m=len(r),len(h); M=[[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): M[i][0]=i
    for j in range(m+1): M[0][j]=j
    for i in range(1,n+1):
        for j in range(1,m+1): M[i][j]=min(M[i-1][j]+1,M[i][j-1]+1,M[i-1][j-1]+(r[i-1]!=h[j-1]))
    i,j=n,m; ed=[]
    while i>0 or j>0:
        if i>0 and j>0 and M[i][j]==M[i-1][j-1]+(r[i-1]!=h[j-1]):
            if r[i-1]!=h[j-1]: ed.append(('ton' if _base_tone(r[i-1])[0]==_base_tone(h[j-1])[0] else 'lettres',i-1))
            i-=1; j-=1
        elif i>0 and M[i][j]==M[i-1][j]+1: ed.append(('suppression',i-1)); i-=1
        else: ed.append(('insertion',i)); j-=1
    return ed
G={}
def init():
    torch.set_num_threads(1)
    from pyctcdecode import build_ctcdecoder
    uni=open(A.uni,encoding='utf-8').read().split()
    G['d']={a:build_ctcdecoder(LABELS,kenlm_model_path=A.lm,unigrams=uni,alpha=a,beta=A.beta) for a in sorted(set(ALPHAS+[A.nbest_alpha]))}
def run(i):
    x=ALL[i]; rt=tokens(x['ref'],False)
    if not rt: return None
    L=len(rt)
    def err(t): return _distance(rt,tokens(t,False))/L
    LPS={c:build(x['lp'],c) for c in CFG}
    r=dict(g=x['group'],w=math.sqrt(L)); d5=G['d'][A.nbest_alpha]
    if not A.auc_only:
        res={}
        for c,lp in LPS.items():
            o={'glouton':err(greedy(lp))}
            for a in ALPHAS: o['lm%g'%a]=err(norm(G['d'][a].decode(lp,beam_width=32)))
            bl=[]
            for b in d5.decode_beams(lp,beam_width=32,prune_history=False):
                t=norm(b[0])
                if t not in bl: bl.append(t)
            o['or16']=min(err(t) for t in bl[:16])
            res[c]=o
        r['res']=res
    beams=[]; seen=set()
    for b in d5.decode_beams(LPS[BASE],beam_width=32,prune_history=False):
        t=norm(b[0])
        if t in seen: continue
        seen.add(t); beams.append((t,float(b[-1])))
    beams=beams[:16]; top=beams[0][0]; ttop=tokens(top,False); etop=err(top); alts=[]
    for j in range(1,len(beams)):
        tj=beams[j][0]; ed=align(ttop,tokens(tj,False))
        if len(ed)!=1: continue
        rel=int(np.sign(etop-err(tj)))
        if rel==0: continue
        alts.append(dict(type=ed[0][0],rel=rel,comb=beams[j][1]-beams[0][1],j=j,d={}))
    if alts:
        sel=[top]+[beams[a['j']][0] for a in alts]
        for c,lp in LPS.items():
            v=exact_logp(torch.from_numpy(lp).double(),sel)
            for k,a in enumerate(alts): a['d'][c]=float(v[k+1]-v[0])
    r['alts']=alts
    return r
def rank(a):
    a=np.asarray(a,float); o=np.argsort(a,kind='mergesort'); r=np.empty(len(a)); r[o]=np.arange(len(a),dtype=float)
    _,inv,cnt=np.unique(a,return_inverse=True,return_counts=True); return (np.bincount(inv,weights=r)/cnt)[inv]
def auc(pos,neg):
    pos=np.array([p for p in pos if not math.isnan(p)]); neg=np.array([p for p in neg if not math.isnan(p)])
    if len(pos)==0 or len(neg)==0: return None
    rk=rank(np.concatenate([pos,neg])); return round(float((rk[:len(pos)].sum()-len(pos)*(len(pos)-1)/2)/(len(pos)*len(neg))),4)
if __name__=='__main__':
    t0=time.time()
    with Pool(A.procs,initializer=init) as p: rows=[r for r in p.map(run,IDX,chunksize=4) if r]
    N=len(rows); W=np.array([r['w'] for r in rows]); GEN=np.array([r['g']=='general' for r in rows])
    def wagg(v):
        v=np.asarray(v,float); o={}
        for g,mk in (('general',GEN),('religieux',~GEN)): o[g]=round(float((W[mk]*v[mk]).sum()/W[mk].sum()),5)
        o['composite']=round(o['general']+0.5*o['religieux'],5); return o
    out=dict(tag=A.tag,split=A.split,couches=LAY,clips=N,kenlm=[os.path.basename(A.lm),ALPHAS,A.beta],configs={k:dict(couches=v[0],mode=v[1],T=v[2]) for k,v in CFG.items()})
    S2={}
    if not A.auc_only:
        for c in CFG:
            o={k:wagg([r['res'][c][k] for r in rows]) for k in rows[0]['res'][c]}
            best=min(ALPHAS,key=lambda a:o['lm%g'%a]['composite']); o['meilleur_alpha']=best; o['meilleur_lm']=o['lm%g'%best]
            S2[c]=o
        out['scores']=S2
    AL=[a for r in rows for a in r['alts']]; AU={}
    for typ in ('tous','ton','lettres','insertion','suppression'):
        sel=[a for a in AL if typ=='tous' or a['type']==typ]
        pos=[a for a in sel if a['rel']==1]; neg=[a for a in sel if a['rel']==-1]
        d=dict(n_meilleures=len(pos),n_pires=len(neg),auc_fusion_kenlm=auc([a['comb'] for a in pos],[a['comb'] for a in neg]))
        for c in CFG:
            d['auc_'+c]=auc([a['d'][c] for a in pos],[a['d'][c] for a in neg])
            d['pct_meilleures_preferees_'+c]=round(100*float(np.mean([a['d'][c]>0 for a in pos])),1) if pos else None
            d['pct_pires_preferees_'+c]=round(100*float(np.mean([a['d'][c]>0 for a in neg])),1) if neg else None
        AU[typ]=d
    out['discrimination_alternatives']=AU
    if A.write_top and not A.auc_only:
        cand=[c for c in CFG if c!=BASE]; cand.sort(key=lambda c:S2[c]['meilleur_lm']['composite'])
        chosen=[BASE]+cand[:A.write_top]; out['selection']=chosen
        for c in chosen:
            its=[dict(id=x['id'],group=x['group'],ref=x['ref'],dur=x['dur'],lp=build(x['lp'],c).astype(np.float16)) for x in ALL]
            pickle.dump({'vocab':voc,'items':its},open(os.path.join(A.outdir,'full_'+c+'.pkl'),'wb'))
        print('SELECTION',chosen)
    out['duree_s']=round(time.time()-t0)
    json.dump(out,open(os.path.join(A.outdir,'scan_'+A.tag+'.json'),'w'),ensure_ascii=False,indent=1)
    for c in S2:
        o=S2[c]; print(c,'glouton',o['glouton']['composite'],'| lm_nbest',o['lm%g'%A.nbest_alpha]['composite'],'| meilleur lm',o['meilleur_lm'],'alpha',o['meilleur_alpha'],'| or16',o['or16']['composite'])
    for typ in ('tous','ton','lettres'):
        d=AU[typ]; print('AUC',typ,'n',d['n_meilleures'],d['n_pires'],'fusion',d['auc_fusion_kenlm'],json.dumps({c:d['auc_'+c] for c in CFG}))
    print('FIN_SCAN',out['duree_s'],'s')
