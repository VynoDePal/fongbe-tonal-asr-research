# Paires tonales pour le DPO : y+ = reference (tonal_target), y- = variante tonale (memes lettres, tons differents) du N-best
# sans modele de langue (faisceau 32 -> 16) ayant la plus forte probabilite CTC exacte. Gardees si logp(y-) >= logp(y+) + min_gap.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys,pickle,math,argparse,time,unicodedata,json
import numpy as np,torch,torch.nn.functional as F
from multiprocessing import Pool
torch.set_num_threads(1)
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from syllabify import tonal_target
ap=argparse.ArgumentParser()
ap.add_argument('--pkl',nargs='+',required=True); ap.add_argument('--out',required=True); ap.add_argument('--procs',type=int,default=14)
ap.add_argument('--beam',type=int,default=32); ap.add_argument('--K',type=int,default=16); ap.add_argument('--min-gap',type=float,default=-3.0)
ap.add_argument('--tune-from',default=S+'/diag_wnb/nb_1000.pkl')
A=ap.parse_args(); t0=time.time()
ITEMS=[]; VOC=None
for f in A.pkl:
    D=pickle.load(open(f,'rb'))
    if VOC is None: VOC=D['vocab']
    assert D['vocab']==VOC, f
    ITEMS+=D['items']; del D
SYM={s:i for i,s in enumerate(VOC)}; LABELS=['']+VOC[1:]
TONE={i for i,s in enumerate(VOC) if len(s)==1 and unicodedata.combining(s)}
TID={x['id'] for x in pickle.load(open(A.tune_from,'rb'))['items']}
print('clips',len(ITEMS),'symboles tonals',len(TONE),flush=True)
G={}
def init():
    torch.set_num_threads(1)
    from pyctcdecode import build_ctcdecoder
    G['d']=build_ctcdecoder(LABELS)
def ids_of(t): return [SYM[c] for c in t if c in SYM]
def skel(q): return [i for i in q if i not in TONE]
def syl(q):
    out=[]
    for i in q:
        if i in TONE and out: out[-1]=(out[-1][0],out[-1][1]+(i,))
        elif i in TONE: out.append((-1,(i,)))
        else: out.append((i,()))
    return out
def exact(lp64,sq):
    n=len(sq); T,V=lp64.shape; L=max(1,max(len(s) for s in sq)); tg=torch.zeros(n,L,dtype=torch.long)
    for j,s in enumerate(sq):
        if s: tg[j,:len(s)]=torch.tensor(s,dtype=torch.long)
    nll=F.ctc_loss(lp64[:,None,:].expand(T,n,V).contiguous(),tg,torch.full((n,),T,dtype=torch.long),torch.tensor([len(s) for s in sq],dtype=torch.long),blank=0,reduction='none',zero_infinity=False)
    v=(-nll).numpy(); return np.where(np.isfinite(v),v,-1e4)
def run(i):
    x=ITEMS[i]; pos=ids_of(tonal_target(x['ref'] or ''))
    if not pos: return None
    lp64=torch.log_softmax(torch.from_numpy(x['lp'].astype(np.float32)).double(),-1)
    texts=[]
    for b in G['d'].decode_beams(lp64.float().numpy(),beam_width=A.beam):
        t=' '.join(b[0].split())
        if t in texts: continue
        texts.append(t)
        if len(texts)>=A.K: break
    sp=skel(pos); seen=set(); cands=[]
    for t in texts:
        q=ids_of(t); tq=tuple(q)
        if q==pos or tq in seen or skel(q)!=sp: continue
        seen.add(tq); cands.append(q)
    top=ids_of(texts[0]) if texts else []
    base=dict(id=x['id'],group=x['group'],top1_correct=(top==pos),top1_tonal=bool(top and top!=pos and skel(top)==sp),ncand=len(cands))
    if not cands: return base
    sc=exact(lp64,[pos]+cands)
    if sc[0]<=-1e3: return base
    j=int(np.argmax(sc[1:])); neg=cands[j]
    a1=syl(pos); a2=syl(neg); nd=sum(1 for u,v in zip(a1,a2) if u!=v) if len(a1)==len(a2) else -1
    return dict(base,pos=pos,neg=neg,ref_pos=float(sc[0]),ref_neg=float(sc[1+j]),gap=float(sc[1+j]-sc[0]),hard=bool(sc[1+j]>=sc[0]),ndiff=nd)
with Pool(A.procs,initializer=init) as p: R=[r for r in p.imap(run,range(len(ITEMS)),chunksize=16) if r is not None]
def st(rs):
    n=max(1,len(rs)); w=[r for r in rs if 'pos' in r]; k=[r for r in w if r['gap']>=A.min_gap]; h=[r for r in w if r['hard']]
    nd=[r['ndiff'] for r in k if r['ndiff']>=0]
    return dict(clips=len(rs),top1_correct=round(sum(r['top1_correct'] for r in rs)/n,4),top1_erreur_tonale_seule=round(sum(r['top1_tonal'] for r in rs)/n,4),
        avec_variante=round(len(w)/n,4),paires_gardees=len(k),part_gardees=round(len(k)/n,4),paires_difficiles=len(h),part_difficiles=round(len(h)/n,4),
        syllabes_differentes_mediane=float(np.median(nd)) if nd else None,ecart_median_gardees=round(float(np.median([r['gap'] for r in k])),4) if k else None)
stats={'tous':st(R),'general':st([r for r in R if r['group']=='general']),'religieux':st([r for r in R if r['group']!='general'])}
if any(r['id'] in TID for r in R):
    stats['reglage']=st([r for r in R if r['id'] in TID]); stats['test']=st([r for r in R if r['id'] not in TID])
keep=[{k:r[k] for k in ('id','group','pos','neg','ref_pos','ref_neg','gap','hard','ndiff')} for r in R if 'pos' in r and r['gap']>=A.min_gap]
print('STATS',json.dumps(stats,ensure_ascii=False),flush=True)
pickle.dump(dict(vocab=VOC,pairs=keep,stats=stats,args=vars(A)),open(A.out,'wb'))
print('FIN_PAIRES',len(keep),'%.0fs'%(time.time()-t0),flush=True)
