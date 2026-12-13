# Etape 0,5 : paires tonales utiles dans le N-best avg70 (KenLM A_5 faisceau 32 -> 16, et sans modele de langue).
# Variante tonale = hypothese du N-best aux lettres identiques au Top 1. Paire difficile = une variante meilleure existe
# et la probabilite CTC exacte du modele prefere quand meme le Top 1 errone (cible d'un DPO tonal).
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys,json,pickle,math,argparse,time,unicodedata,collections,random
import numpy as np, torch, torch.nn.functional as F
from multiprocessing import Pool
torch.set_num_threads(1)
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import tokens,_distance
from syllabify import tonal_target
ap=argparse.ArgumentParser()
ap.add_argument('--pkl',required=True); ap.add_argument('--out',required=True); ap.add_argument('--procs',type=int,default=14); ap.add_argument('--limit',type=int,default=0)
ap.add_argument('--lm',default=S+'/lm/A_5.bin'); ap.add_argument('--uni',default=S+'/lm/A.unigrams.txt')
ap.add_argument('--alpha',type=float,default=0.5); ap.add_argument('--beta',type=float,default=0.5); ap.add_argument('--beam',type=int,default=32); ap.add_argument('--K',type=int,default=16)
A=ap.parse_args(); t0=time.time()
TONES={chr(c) for c in (0x300,0x301,0x302,0x304,0x30C)}
def skel(t): return ' '.join(''.join(c for c in unicodedata.normalize('NFD',t) if c not in TONES).split())
def r5(v): return round(float(v),5)
D=pickle.load(open(A.pkl,'rb')); VOC=D['vocab']; ITEMS=D['items']; META=D.get('meta',{}); del D
if A.limit and len(ITEMS)>A.limit: ITEMS=random.Random(0).sample(ITEMS,A.limit)
SYM={s:i for i,s in enumerate(VOC)}; LABELS=['']+VOC[1:]
G={}
def init():
    torch.set_num_threads(1)
    from pyctcdecode import build_ctcdecoder
    uni=open(A.uni,encoding='utf-8').read().split()
    G['lm']=build_ctcdecoder(LABELS,kenlm_model_path=A.lm,unigrams=uni,alpha=A.alpha,beta=A.beta)
    G['nolm']=build_ctcdecoder(LABELS)
def exact(lp64,texts):
    sq=[[SYM[c] for c in t if c in SYM] for t in texts]; n=len(sq); T,V=lp64.shape
    L=max(1,max(len(s) for s in sq)); tg=torch.zeros(n,L,dtype=torch.long)
    for j,s in enumerate(sq):
        if s: tg[j,:len(s)]=torch.tensor(s,dtype=torch.long)
    nll=F.ctc_loss(lp64[:,None,:].expand(T,n,V).contiguous(),tg,torch.full((n,),T,dtype=torch.long),torch.tensor([len(s) for s in sq],dtype=torch.long),blank=0,reduction='none',zero_infinity=False)
    v=(-nll).numpy(); return np.where(np.isfinite(v),v,-1e4)
def nbest(dec,lpn):
    texts=[];comb=[]
    for b in dec.decode_beams(lpn,beam_width=A.beam):
        t=' '.join(b[0].split())
        if t in texts: continue
        texts.append(t); comb.append(float(b[-1]))
        if len(texts)>=A.K: break
    return texts,comb
def run(i):
    x=ITEMS[i]; R=tokens(x['ref'] or '',False)
    if not R: return None
    lp64=torch.log_softmax(torch.from_numpy(x['lp'].astype(np.float32)).double(),-1); lpn=lp64.float().numpy()
    reft=tonal_target(x['ref'] or '')
    o=dict(id=x['id'],gen=x['group']=='general',n=len(R),R=R,Rs=tokens(skel(x['ref']),False),ctc_ref=float(exact(lp64,[reft])[0]) if reft else -1e4)
    for name in ('lm','nolm'):
        texts,comb=nbest(G[name],lpn)
        if not texts: o[name]=None; continue
        o[name]=dict(texts=texts,ctc=[float(v) for v in exact(lp64,texts)],E=[_distance(R,tokens(t,False))/len(R) for t in texts])
    return o
with Pool(A.procs,initializer=init) as p: RES=[r for r in p.map(run,range(len(ITEMS)),chunksize=4) if r is not None]
print('clips',len(RES),'decodage %.0fs'%(time.time()-t0),flush=True)
def stats(src):
    rows=[]; pairs=collections.Counter()
    for o in RES:
        s=o[src]
        if s is None: continue
        T=s['texts']; E=np.array(s['E']); ctc=np.array(s['ctc']); sk=[skel(t) for t in T]
        va=[i for i in range(len(T)) if sk[i]==sk[0]]
        b=min(va,key=lambda i:(E[i],i)); better=bool(E[b]<E[0]-1e-12)
        H0=tokens(T[0],False); Hb=tokens(T[b],False)
        nd=sum(1 for u,v in zip(H0,Hb) if u!=v) if (better and len(H0)==len(Hb)) else None
        tone_only=bool(tokens(skel(T[0]),False)==o['Rs'] and E[0]>1e-12)
        if tone_only and len(H0)==o['n']:
            for r,h in zip(o['R'],H0):
                if r!=h: pairs[r+' -> '+h]+=1
        rows.append(dict(gen=o['gen'],w=math.sqrt(o['n']),e0=E[0],eb=E[b],eor=E.min(),nvar=len(va),better=better,
            hard=bool(better and ctc[0]>=ctc[b]),easy=bool(better and ctc[0]<ctc[b]),rank=b,nd=nd,exact=bool(better and E[b]<1e-12),
            tone_only=tone_only,ref_worse=bool(tone_only and o['ctc_ref']<ctc[0]),margin=float(ctc[0]-ctc[b]) if better else None))
    N=len(rows); GEN=np.array([r['gen'] for r in rows]); W=np.array([r['w'] for r in rows])
    def comp(k):
        e=np.array([r[k] for r in rows]); o={}
        for gn,m in (('general',GEN),('religieux',~GEN)): o[gn]=r5((W[m]*e[m]).sum()/W[m].sum()) if m.any() else None
        o['composite']=r5((o['general'] or 0)+0.5*(o['religieux'] or 0)); return o
    def fr(k,m=None):
        v=np.array([r[k] for r in rows],dtype=float); m=np.ones(N,bool) if m is None else m; return r5(v[m].mean()) if m.any() else None
    bt=[r for r in rows if r['better']]; hd=[r for r in rows if r['hard']]
    out=dict(clips=N,general=int(GEN.sum()),religieux=int((~GEN).sum()),top1=comp('e0'),oracle_tonal=comp('eb'),oracle16=comp('eor'),
        variantes_tonales_moy=fr('nvar'),meilleure_variante_existe=fr('better'),meilleure_variante_general=fr('better',GEN),meilleure_variante_religieux=fr('better',~GEN),
        paires_difficiles_ctc_prefere_erreur=fr('hard'),paires_difficiles_general=fr('hard',GEN),paires_difficiles_religieux=fr('hard',~GEN),
        paires_faciles_ctc_juste=fr('easy'),variante_egale_reference=fr('exact'),erreurs_uniquement_tonales=fr('tone_only'),
        ctc_prefere_top1_a_la_reference_tonale=fr('ref_worse'),
        rang_median_bonne_variante=float(np.median([r['rank'] for r in bt])) if bt else None,
        syllabes_differentes_mediane=float(np.median([r['nd'] for r in bt if r['nd'] is not None])) if bt else None,
        marge_ctc_mediane_paires_difficiles=r5(np.median([r['margin'] for r in hd])) if hd else None,
        confusions_top=pairs.most_common(15))
    if META:
        pg,pr=META['pool_general'],META['pool_religieux']
        out['extrapolation_corpus_fiable']=dict(pool_general=pg,pool_religieux=pr,
            paires_difficiles=int(round((out['paires_difficiles_general'] or 0)*pg+(out['paires_difficiles_religieux'] or 0)*pr)),
            clips_avec_meilleure_variante=int(round((out['meilleure_variante_general'] or 0)*pg+(out['meilleure_variante_religieux'] or 0)*pr)))
    return out
OUT=dict(pkl=A.pkl,lm=A.lm,avec_kenlm=stats('lm'),sans_lm=stats('nolm'))
print(json.dumps(OUT,ensure_ascii=False,indent=1,default=str),flush=True)
json.dump(OUT,open(A.out,'w'),indent=1,ensure_ascii=False,default=str)
print('FIN_TON05 %.0fs'%(time.time()-t0),flush=True)
