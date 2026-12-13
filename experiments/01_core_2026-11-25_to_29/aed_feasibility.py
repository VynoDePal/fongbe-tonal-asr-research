# Faisabilite d'un decodeur AED leger sur l'encodeur W2V-BERT (aucun entrainement : poids aleatoires, mesures de cout).
# Parametres exacts, taille FP32/INT8, FLOPs analytiques, temps de teacher forcing sur UN thread CPU, FP32 et INT8 dynamique.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import sys, csv, json, time, math, io, argparse
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, soundfile as sf
torch.set_num_threads(1)
try: torch.set_num_interop_threads(1)
except RuntimeError: pass
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from syllabify import tonal_target
ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); ap.add_argument('--reps',type=int,default=7); ap.add_argument('--rtf-base',type=float,default=0.713)
a=ap.parse_args()
V=37; ENC=1024; FPS=50  # 36 symboles (blank=0 sert aussi de remplissage) + <sos/eos> partage, trames encodeur toutes les 20 ms
class Attn(nn.Module):
    def __init__(s,d,h):
        super().__init__(); s.h=h; s.q=nn.Linear(d,d); s.k=nn.Linear(d,d); s.v=nn.Linear(d,d); s.o=nn.Linear(d,d)
    def split(s,x): B,L,D=x.shape; return x.view(B,L,s.h,D//s.h).transpose(1,2)
    def kv(s,m): return s.split(s.k(m)),s.split(s.v(m))
    def forward(s,x,k,v,causal):
        y=F.scaled_dot_product_attention(s.split(s.q(x)),k,v,is_causal=causal); B,H,L,Dh=y.shape
        return s.o(y.transpose(1,2).reshape(B,L,H*Dh))
class Layer(nn.Module):
    def __init__(s,d,h):
        super().__init__(); s.ln1=nn.LayerNorm(d); s.ln2=nn.LayerNorm(d); s.ln3=nn.LayerNorm(d); s.sa=Attn(d,h); s.ca=Attn(d,h); s.f1=nn.Linear(d,4*d); s.f2=nn.Linear(4*d,d)
    def forward(s,x,ck,cv):
        h=s.ln1(x); k,v=s.sa.kv(h); x=x+s.sa(h,k,v,True)
        x=x+s.ca(s.ln2(x),ck,cv,False)
        return x+s.f2(F.relu(s.f1(s.ln3(x))))
class Dec(nn.Module):
    def __init__(s,d,L,h):
        super().__init__(); s.d=d; s.mem=nn.Linear(ENC,d); s.emb=nn.Embedding(V,d); s.layers=nn.ModuleList([Layer(d,h) for _ in range(L)]); s.ln=nn.LayerNorm(d); s.out=nn.Linear(d,V)
        pos=torch.arange(1024)[:,None]; div=torch.exp(torch.arange(0,d,2)*(-math.log(10000.0)/d)); pe=torch.zeros(1024,d); pe[:,0::2]=torch.sin(pos*div); pe[:,1::2]=torch.cos(pos*div)
        s.register_buffer('pe',pe,persistent=False)
    def cross_kv(s,enc): m=s.mem(enc); return [l.ca.kv(m) for l in s.layers]
    def forward(s,ys,kvs):
        x=s.emb(ys)*math.sqrt(s.d)+s.pe[:ys.shape[1]]; N=ys.shape[0]
        for l,(k,v) in zip(s.layers,kvs): x=l(x,k.expand(N,-1,-1,-1),v.expand(N,-1,-1,-1))
        return torch.log_softmax(s.out(s.ln(x)),-1)
    def score(s,enc,ys,tg): return s(ys,s.cross_kv(enc)).gather(-1,tg[...,None])[...,0].sum(1)
    def score_naive(s,enc,ys,tg): return s(ys,s.cross_kv(enc.expand(ys.shape[0],-1,-1))).gather(-1,tg[...,None])[...,0].sum(1)
def nbytes(m): b=io.BytesIO(); torch.save(m.state_dict(),b); return b.tell()
def flops(d,L,T,N,Lt):
    fixed=2*T*ENC*d+L*2*(2*T*d*d)
    per_tok=L*(2*14*d*d)+2*d*V
    attn=L*(2*2*Lt*d/2+2*2*T*d)
    return fixed+N*Lt*(per_tok+attn)
def rows(f): return list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
tr=[r for r in rows('Train_reliable')+rows('Train_religious')]
C=np.array([len(tonal_target(r['transcription'] or '')) for r in tr],float); Dd=np.array([float(r['duration']) for r in tr]); cps=float(C.sum()/Dd.sum())
te=rows('Test'); tdur=np.array([sf.info(S+'/data/'+r['audio_path']).duration for r in te])
chunks=[]
for d in tdur:
    s0=0.0
    while s0<d:
        c=min(20.0,d-s0)
        if c>=0.05: chunks.append(c)
        s0+=20.0
chunks=np.array(chunks)
stats=dict(caracteres_par_s=round(cps,2),caracteres_par_clip_p50_p95_max=[float(x) for x in np.percentile(C,[50,95,100])],test_clips=len(te),test_heures=round(float(tdur.sum())/3600,3),
    test_duree_p50_p95_max=[round(float(x),1) for x in np.percentile(tdur,[50,95,100])],test_segments_20s=len(chunks))
print('STATS',json.dumps(stats),flush=True)
def bench(f,T,N,Lt):
    enc=torch.randn(1,T,ENC); ys=torch.randint(1,V,(N,Lt)); tg=torch.randint(1,V,(N,Lt))
    with torch.inference_mode():
        for _ in range(2): f(enc,ys,tg)
        ts=[]
        for _ in range(a.reps): t=time.perf_counter(); f(enc,ys,tg); ts.append(time.perf_counter()-t)
    return float(np.median(ts))
def bench_ctc(T,N,Lt):
    lp=torch.log_softmax(torch.randn(T,1,36,dtype=torch.float64),-1); tg=torch.randint(1,36,(N,Lt))
    f=lambda: F.ctc_loss(lp.expand(T,N,36).contiguous(),tg,torch.full((N,),T),torch.full((N,),Lt),blank=0,reduction='none')
    with torch.inference_mode():
        f(); ts=[]
        for _ in range(a.reps): t=time.perf_counter(); f(); ts.append(time.perf_counter()-t)
    return float(np.median(ts))
DURS=[2.0,4.0,8.0,12.0,16.0,20.0]; RES={'stats':stats,'configs':{}}
torch.manual_seed(0)
for nm,(d,L,h) in {'2x256':(256,2,4),'4x256':(256,4,4),'4x512':(512,4,8)}.items():
    m=Dec(d,L,h).eval(); npar=sum(p.numel() for p in m.parameters())
    br=dict(projection_memoire=sum(p.numel() for p in m.mem.parameters()),embedding_et_sortie=sum(p.numel() for p in m.emb.parameters())+sum(p.numel() for p in m.out.parameters()),couches=sum(p.numel() for p in m.layers.parameters()),ln_finale=sum(p.numel() for p in m.ln.parameters()))
    q=torch.ao.quantization.quantize_dynamic(Dec(d,L,h).eval(),{nn.Linear},dtype=torch.qint8)
    nq=sum(1 for x in q.modules() if type(x).__name__=='Linear' and 'quantized' in type(x).__module__)
    cf=dict(d=d,couches=L,tetes=h,vocab=V,parametres=npar,detail=br,octets_fp32=nbytes(m),octets_int8=nbytes(q),linear_int8=nq,temps_ms={},flops_8s_16hyp=None)
    Lt8=int(round(cps*8))+1; cf['flops_8s_16hyp']=int(flops(d,L,8*FPS,16,Lt8))
    for prec,mod in (('fp32',m),('int8',q)):
        tt={}
        for N in (16,4):
            tt['N%d'%N]={str(int(du)):round(1000*bench(mod.score,int(du*FPS),N,int(round(cps*du))+1),2) for du in DURS}
        tt['N16_sans_cache_kv_8s']=round(1000*bench(mod.score_naive,8*FPS,16,Lt8),2)
        cf['temps_ms'][prec]=tt
        for N in (16,4):
            ms=np.array([tt['N%d'%N][str(int(du))] for du in DURS]); tot=float(np.interp(chunks,DURS,ms).sum())/1000
            cf.setdefault('rtf_ajoute',{})[prec+'_N%d'%N]=round(tot/float(tdur.sum()),4)
    print('CONFIG',nm,json.dumps(cf),flush=True); RES['configs'][nm]=cf
RES['ctc_exact_ms_N16']={str(int(du)):round(1000*bench_ctc(int(du*FPS),16,int(round(cps*du))+1),2) for du in DURS}
ms=np.array([RES['ctc_exact_ms_N16'][str(int(du))] for du in DURS]); RES['ctc_exact_rtf_ajoute_N16']=round(float(np.interp(chunks,DURS,ms).sum())/1000/float(tdur.sum()),4)
RES['rtf_base_w2v_full']=a.rtf_base; RES['marge_rtf']=round(1-a.rtf_base,3)
json.dump(RES,open(a.out,'w'),indent=1)
print('CTC',json.dumps(RES['ctc_exact_ms_N16']),RES['ctc_exact_rtf_ajoute_N16'])
print('FIN_FEAS',flush=True)
