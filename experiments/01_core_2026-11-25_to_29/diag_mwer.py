# Diagnostic du signal MWER (aucun entrainement).
# A = N-best CTC sans KenLM pondere par P_CTC exacte ; S = hypotheses echantillonnees (generateur MWER) ponderees par P_CTC exacte ;
# B = N-best avec KenLM pondere par P_CTC exacte ; C = N-best avec KenLM pondere par le score de fusion CTC+KenLM du faisceau.
# P_CTC exacte = somme sur tous les chemins (ctc_loss en double precision) de la transcription normalisee ; distincte du score approche du faisceau.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys, pickle, math, json, argparse, random, time, collections, hashlib
import numpy as np
from multiprocessing import Pool
S='/workspace/zindi'
sys.path.insert(0,S+'/official'); sys.path.insert(0,S+'/scripts')
import torch, torch.nn.functional as F
torch.set_num_threads(1)
from score import tokens, _distance, _base_tone, TONE_NAMES
import mwer_lib as ML
ap=argparse.ArgumentParser()
ap.add_argument('--pkl',required=True); ap.add_argument('--split',required=True,choices=['val','train'])
ap.add_argument('--lm',required=True); ap.add_argument('--uni',required=True); ap.add_argument('--alpha',type=float,required=True); ap.add_argument('--beta',type=float,required=True)
ap.add_argument('--beam',type=int,default=32); ap.add_argument('--nsamp',type=int,default=48); ap.add_argument('--maxh',type=int,default=16)
ap.add_argument('--procs',type=int,default=14); ap.add_argument('--model',required=True); ap.add_argument('--tag',required=True); ap.add_argument('--outdir',required=True)
A=ap.parse_args()
D=pickle.load(open(A.pkl,'rb')); voc=D['vocab']; items=D['items']; del D
if A.split=='val':
    rg=random.Random(0); gi=[x for x in items if x['group']=='general']; ri=[x for x in items if x['group']=='religieux']
    items=rg.sample(gi,700)+rg.sample(ri,300)
ITEMS=items; SYM={s:i for i,s in enumerate(voc)}; LABELS=['']+voc[1:]
KS=(1,2,4,8,16,32)
G={}
def init():
    torch.set_num_threads(1)
    from pyctcdecode import build_ctcdecoder
    uni=open(A.uni,encoding='utf-8').read().split()
    G['d0']=build_ctcdecoder(LABELS)
    G['d1']=build_ctcdecoder(LABELS,kenlm_model_path=A.lm,unigrams=uni,alpha=A.alpha,beta=A.beta)
def norm(t): return ' '.join(t.split())
def exact_logp(lp64,texts):
    ids=[[SYM[c] for c in t if c in SYM] for t in texts]; n=len(ids); T,V=lp64.shape
    L=max(1,max(len(s) for s in ids)); tg=torch.zeros(n,L,dtype=torch.long)
    for j,s in enumerate(ids):
        if s: tg[j,:len(s)]=torch.tensor(s,dtype=torch.long)
    nll=F.ctc_loss(lp64[:,None,:].expand(T,n,V).contiguous(),tg,torch.full((n,),T,dtype=torch.long),torch.tensor([len(s) for s in ids],dtype=torch.long),blank=0,reduction='none',zero_infinity=False)
    return (-nll).numpy()
def rank(a):
    a=np.asarray(a,float); o=np.argsort(a,kind='mergesort'); r=np.empty(len(a)); r[o]=np.arange(len(a),dtype=float)
    _,inv,cnt=np.unique(a,return_inverse=True,return_counts=True); return (np.bincount(inv,weights=r)/cnt)[inv]
def spear(x,y):
    if len(x)<3: return None
    rx=rank(x); ry=rank(y)
    if rx.std()==0 or ry.std()==0: return None
    return float(np.corrcoef(rx,ry)[0,1])
def tname(t): return '+'.join(TONE_NAMES.get(c,c) for c in t) or 'sans_ton'
def ops(r,h):
    n,m=len(r),len(h); M=[[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): M[i][0]=i
    for j in range(m+1): M[0][j]=j
    for i in range(1,n+1):
        for j in range(1,m+1): M[i][j]=min(M[i-1][j]+1,M[i][j-1]+1,M[i-1][j-1]+(r[i-1]!=h[j-1]))
    i,j=n,m; o=dict(ins=0,dl=0,sb=0,to=0); conf=collections.Counter()
    while i>0 or j>0:
        if i>0 and j>0 and M[i][j]==M[i-1][j-1]+(r[i-1]!=h[j-1]):
            if r[i-1]!=h[j-1]:
                o['sb']+=1; br,tr=_base_tone(r[i-1]); bh,th=_base_tone(h[j-1])
                if br==bh: o['to']+=1; conf[tname(tr)+'>'+tname(th)]+=1
            i-=1; j-=1
        elif i>0 and M[i][j]==M[i-1][j]+1: o['dl']+=1; i-=1
        else: o['ins']+=1; j-=1
    o['conf']=dict(conf); return o
def stats(texts,s,e,TK,want_ops,rt):
    s=np.asarray(s,float); sf=np.where(np.isfinite(s),s,-1e30); e=np.asarray(e,float); n=len(e)
    p=np.exp(sf-sf.max()); p/=p.sum(); em=e.min(); ia=int(np.argmax(sf))
    K=min(16,n); pk=p[:K]/p[:K].sum(); imbr=0
    if K>1:
        Mx=np.zeros((K,K))
        for a in range(K):
            for b in range(a+1,K):
                d=_distance(TK[texts[a]],TK[texts[b]]); Mx[a,b]=d; Mx[b,a]=d
        imbr=int((Mx@pk).argmin())
    H=float(-(p*np.log(np.maximum(p,1e-300))).sum()); mu=float((p*e).sum())
    o=dict(n=n,top1=float(e[0]),amax=float(e[ia]),mbr=float(e[imbr]),orc={k:float(e[:k].min()) for k in KS},risk=mu,
        rstd=math.sqrt(max(0.0,float((p*(e-mu)**2).sum()))),estd=float(e.std()),diff=bool(e.max()>em),better=bool(em<e[0]),
        H=H,Hn=(H/math.log(n) if n>1 else 0.0),mbest=float(p[e<=em+1e-12].sum()),ptop1=float(p[0]),abest=bool(e[ia]<=em+1e-12),sp=spear(sf,e))
    if want_ops:
        i16=int(np.argmin(e[:16])); i32=int(np.argmin(e[:32]))
        o['ops']={'top1':ops(rt,TK[texts[0]]),'or16':ops(rt,TK[texts[i16]]),'or32':ops(rt,TK[texts[i32]])}
    return o
def run(i):
    x=ITEMS[i]; rt=tokens(x['ref'],False)
    if not rt: return None
    lp64=torch.log_softmax(torch.from_numpy(x['lp'].astype(np.float32)).double(),-1); lpn=lp64.float().numpy()
    sq=[]; prev=-1
    for k in lpn.argmax(-1).tolist():
        if k!=prev and k!=0: sq.append(voc[k])
        prev=k
    gtxt=norm(''.join(sq))
    def beams(d):
        out=[]; seen=set()
        for b in d.decode_beams(lpn,beam_width=A.beam):
            t=norm(b[0])
            if t in seen: continue
            seen.add(t); out.append((t,float(b[-2]),float(b[-1])))
        return out
    bA=beams(G['d0']); bB=beams(G['d1'])
    gen=torch.Generator(); gen.manual_seed(1000+i)
    hy,nd,gr=ML.nbest_sample(lp64.float(),A.nsamp,A.maxh,1.0,gen)
    tS=[]
    for h in hy:
        t=ML.ids2text(h,voc)
        if t not in tS: tS.append(t)
    if not tS: tS=[gtxt]
    tA=[t for t,_,_ in bA]; tB=[t for t,_,_ in bB]
    allt=list(dict.fromkeys([gtxt]+tA+tB+tS))
    LP=dict(zip(allt,exact_logp(lp64,allt))); TK={t:tokens(t,False) for t in allt}; ER={t:_distance(rt,TK[t])/len(rt) for t in allt}
    cfg={'A':stats(tA,[LP[t] for t in tA],[ER[t] for t in tA],TK,True,rt),
         'S':stats(tS,[LP[t] for t in tS],[ER[t] for t in tS],TK,False,rt),
         'B':stats(tB,[LP[t] for t in tB],[ER[t] for t in tB],TK,True,rt),
         'C':stats(tB,[c for _,_,c in bB],[ER[t] for t in tB],TK,False,rt)}
    apx={'A':(spear([l for _,l,_ in bA],[LP[t] for t in tA]),float(np.mean([abs(l-LP[t]) for t,l,_ in bA]))),
         'B':(spear([l for _,l,_ in bB],[LP[t] for t in tB]),float(np.mean([abs(l-LP[t]) for t,l,_ in bB])))}
    return dict(id=x['id'],g=x['group'],w=math.sqrt(len(rt)),L=len(rt),greedy=dict(e=ER[gtxt],ops=ops(rt,TK[gtxt])),cfg=cfg,apx=apx,nd49=nd)
if __name__=='__main__':
    t0=time.time()
    with Pool(A.procs,initializer=init) as p: rows=[r for r in p.map(run,range(len(ITEMS)),chunksize=4) if r]
    N=len(rows); W=np.array([r['w'] for r in rows]); GEN=np.array([r['g']=='general' for r in rows]); LEN=np.array([r['L'] for r in rows])
    def wagg(v):
        v=np.asarray(v,float); o={}
        for g,mk in (('general',GEN),('religieux',~GEN)): o[g]=round(float((W[mk]*v[mk]).sum()/W[mk].sum()),5)
        o['composite']=round(o['general']+0.5*o['religieux'],5); return o
    def magg(v,scale=1.0):
        v=np.array([np.nan if x is None else float(x) for x in v]); o={}
        for g,mk in (('tous',np.ones(N,bool)),('general',GEN),('religieux',~GEN)):
            q=v[mk]; q=q[~np.isnan(q)]; o[g]=round(float(q.mean())*scale,4) if len(q) else None
        return o
    res=dict(tag=A.tag,modele=A.model,split=A.split,pkl=A.pkl,kenlm=[os.path.basename(A.lm),A.alpha,A.beta],faisceau=A.beam,echantillonnage=[A.nsamp,A.maxh],
             clips=N,clips_general=int(GEN.sum()),clips_religieux=int((~GEN).sum()),ids_sha1=hashlib.sha1('|'.join(r['id'] for r in rows).encode()).hexdigest()[:16])
    res['glouton']=wagg([r['greedy']['e'] for r in rows]); res['transcriptions_distinctes_sur_49_tirages']=magg([r['nd49'] for r in rows])
    C={}
    for c in ('A','S','B','C'):
        rr=[r['cfg'][c] for r in rows]; d={}
        d['top1']=wagg([x['top1'] for x in rr]); d['argmax_poids']=wagg([x['amax'] for x in rr]); d['mbr16']=wagg([x['mbr'] for x in rr])
        for k in KS: d['oracle@%d'%k]=wagg([x['orc'][k] for x in rr])
        for k in (16,32):
            d['marge_oracle%d_abs'%k]=round(d['top1']['composite']-d['oracle@%d'%k]['composite'],5); d['marge_oracle%d_rel_pct'%k]=round(100*d['marge_oracle%d_abs'%k]/d['top1']['composite'],2)
        d['risque_attendu']=wagg([x['risk'] for x in rr])
        d['hyp_distinctes']=magg([x['n'] for x in rr]); d['pct_clips_meilleure_que_top1']=magg([x['better'] for x in rr],100); d['pct_clips_recompenses_differentes']=magg([x['diff'] for x in rr],100)
        d['ecart_type_erreurs']=magg([x['estd'] for x in rr]); d['ecart_type_risque_sous_p']=magg([x['rstd'] for x in rr])
        d['entropie']=magg([x['H'] for x in rr]); d['entropie_normalisee']=magg([x['Hn'] for x in rr]); d['masse_meilleures_hyp']=magg([x['mbest'] for x in rr]); d['p_top1']=magg([x['ptop1'] for x in rr])
        d['pct_argmax_poids_est_meilleure']=magg([x['abest'] for x in rr],100); d['spearman_poids_erreur']=magg([x['sp'] for x in rr]); d['clips_spearman']=int(sum(x['sp'] is not None for x in rr))
        C[c]=d
    res['configs']=C
    res['score_faisceau_vs_proba_exacte']={c:dict(spearman=magg([r['apx'][c][0] for r in rows]),ecart_abs_moyen_nats=magg([r['apx'][c][1] for r in rows])) for c in ('A','B')}
    def decomp(get):
        o={}
        for g,mk in (('general',GEN),('religieux',~GEN)):
            idx=np.where(mk)[0]; n=float(LEN[idx].sum()); tot=collections.Counter(); conf=collections.Counter()
            for i in idx:
                op=get(rows[i])
                for k in ('ins','dl','sb','to'): tot[k]+=op[k]
                conf.update(op['conf'])
            o[g]=dict(insertions=round(tot['ins']/n,5),suppressions=round(tot['dl']/n,5),substitutions=round(tot['sb']/n,5),erreurs_ton_seul=round(tot['to']/n,5),
                      erreurs_independantes_des_tons=round((tot['ins']+tot['dl']+tot['sb']-tot['to'])/n,5),total=round((tot['ins']+tot['dl']+tot['sb'])/n,5),confusions_ton=dict(conf.most_common(10)),syllabes_ref=int(n))
        return o
    DEC={'glouton':decomp(lambda r:r['greedy']['ops'])}
    for c in ('A','B'):
        for k in ('top1','or16','or32'): DEC[c+'_'+k]=decomp(lambda r,c=c,k=k: r['cfg'][c]['ops'][k])
    MET=('insertions','suppressions','substitutions','erreurs_ton_seul','erreurs_independantes_des_tons','total')
    res['decomposition_erreurs']=DEC
    res['corrigeable_par_oracle']={c+'_'+k:{g:{m_:round(DEC[c+'_top1'][g][m_]-DEC[c+'_'+k][g][m_],5) for m_ in MET} for g in ('general','religieux')} for c in ('A','B') for k in ('or16','or32')}
    res['duree_s']=round(time.time()-t0)
    json.dump(res,open(os.path.join(A.outdir,'diag_'+A.tag+'.json'),'w'),ensure_ascii=False,indent=1)
    print('DIAG',A.tag,'clips',N,'ids',res['ids_sha1'],'glouton',res['glouton'])
    for c in ('A','S','B','C'):
        d=C[c]; print(' ',c,'top1',d['top1']['composite'],'argmax',d['argmax_poids']['composite'],'mbr',d['mbr16']['composite'],'or16',d['oracle@16']['composite'],'or32',d['oracle@32']['composite'],'distinct',d['hyp_distinctes']['tous'],'diff%',d['pct_clips_recompenses_differentes']['tous'],'Hn',d['entropie_normalisee']['tous'],'masse_best',d['masse_meilleures_hyp']['tous'],'sp',d['spearman_poids_erreur']['tous'],'risque',d['risque_attendu']['composite'])
    print('FIN_DIAG',res['duree_s'],'s')
