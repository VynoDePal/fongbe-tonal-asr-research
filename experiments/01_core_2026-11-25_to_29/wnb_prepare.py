# N-best W2V-BERT + KenLM sur l'echantillon de validation de why_nbest.py (700 generaux + 300 religieux, graine 0).
# Faisceau de production (32 -> 16 hypotheses distinctes) et faisceau elargi (64 -> 32), log-probabilite CTC exacte.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys, pickle, random, time, argparse
import numpy as np
from multiprocessing import Pool
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
import torch, torch.nn.functional as F
torch.set_num_threads(1)
ap=argparse.ArgumentParser()
ap.add_argument('--pkl',default=S+'/lm/val_logprobs_w2v.pkl')
ap.add_argument('--lm',default=S+'/lm/A_5.bin'); ap.add_argument('--uni',default=S+'/lm/A.unigrams.txt')
ap.add_argument('--alpha',type=float,default=0.5); ap.add_argument('--beta',type=float,default=0.5)
ap.add_argument('--beams',default='32,64'); ap.add_argument('--K',default='16,32')
ap.add_argument('--all',action='store_true'); ap.add_argument('--limit',type=int,default=0)
ap.add_argument('--procs',type=int,default=14); ap.add_argument('--out',required=True)
ap.add_argument('--whdir',default=S+'/runs/whisper')
A=ap.parse_args()
BW=[int(v) for v in A.beams.split(',')]; KS=[int(v) for v in A.K.split(',')]
D=pickle.load(open(A.pkl,'rb')); voc=D['vocab']; items=D['items']; del D
if not A.all:
    rg=random.Random(0); gi=[x for x in items if x['group']=='general']; ri=[x for x in items if x['group']=='religieux']
    items=rg.sample(gi,700)+rg.sample(ri,300)
    if A.limit:
        ng=int(A.limit*0.7); items=items[:ng]+items[700:700+A.limit-ng]
ITEMS=items; SYM={s:i for i,s in enumerate(voc)}; LABELS=['']+voc[1:]
import json, math
WJ={}
for f in ('val_general.jsonl','val_religious.jsonl'):
    for l in open(os.path.join(A.whdir,f),encoding='utf-8'):
        r=json.loads(l); WJ[r['id']]=(r['greedy'],[b[0] for b in r['beams']])
LN10=math.log(10)
G={}
def init():
    torch.set_num_threads(1)
    from pyctcdecode import build_ctcdecoder
    uni=open(A.uni,encoding='utf-8').read().split()
    G['d']=build_ctcdecoder(LABELS,kenlm_model_path=A.lm,unigrams=uni,alpha=A.alpha,beta=A.beta)
    import kenlm
    G['lm']=kenlm.Model(A.lm); G['uni']=set(uni)
def norm(t): return ' '.join(t.split())
def exact_logp(lp64,texts):
    ids=[[SYM[c] for c in t if c in SYM] for t in texts]; n=len(ids); T,V=lp64.shape
    L=max(1,max(len(s) for s in ids)); tg=torch.zeros(n,L,dtype=torch.long)
    for j,s in enumerate(ids):
        if s: tg[j,:len(s)]=torch.tensor(s,dtype=torch.long)
    nll=F.ctc_loss(lp64[:,None,:].expand(T,n,V).contiguous(),tg,torch.full((n,),T,dtype=torch.long),torch.tensor([len(s) for s in ids],dtype=torch.long),blank=0,reduction='none',zero_infinity=False)
    return (-nll).numpy()
def run(i):
    x=ITEMS[i]
    lp64=torch.log_softmax(torch.from_numpy(x['lp'].astype(np.float32)).double(),-1); lpn=lp64.float().numpy()
    H={}
    for bw,K in zip(BW,KS):
        seen=[]
        for b in G['d'].decode_beams(lpn,beam_width=bw):
            t=norm(b[0])
            if t in seen: continue
            seen.append(t); h=H.setdefault(t,{'text':t})
            h['rank%d'%bw]=len(seen)-1; h['logit%d'%bw]=float(b[-2]); h['comb%d'%bw]=float(b[-1])
            if len(seen)>=K: break
    g,wb=WJ[x['id']]
    for j,t in enumerate(wb):
        h=H.setdefault(norm(t),{'text':norm(t)})
        if 'wh_rank' not in h: h['wh_rank']=j
    H.setdefault(norm(g),{'text':norm(g)})['wh_greedy']=True
    texts=list(H); L=exact_logp(lp64,texts)
    for t,l in zip(texts,L):
        ws=t.split(); noov=sum(1 for w in ws if w not in G['uni'])
        H[t].update(ctc=float(l),lmU=float(LN10*(G['lm'].score(t,bos=True,eos=True)-10.0*noov)),nw=len(ws),noov=noov,oovc=sum(1 for ch in t if ch!=' ' and ch not in SYM))
    return dict(id=x['id'],group=x['group'],ref=x['ref'],dur=float(x['dur']),T=int(x['lp'].shape[0]),hyps=list(H.values()))
if __name__=='__main__':
    t0=time.time()
    with Pool(A.procs,initializer=init) as p: rows=p.map(run,range(len(ITEMS)),chunksize=4)
    pickle.dump({'args':vars(A),'vocab':voc,'items':rows},open(A.out,'wb'))
    nd=[len(r['hyps']) for r in rows]
    print('FIN_PREPARE clips',len(rows),'hyp_union_moy %.1f'%np.mean(nd),'audio %.0fs'%sum(r['dur'] for r in rows),'duree %.0fs'%(time.time()-t0),flush=True)
