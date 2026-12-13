# Factorisation SVD tronquee, sans reentrainement, des 144 matrices de l'encodeur de XLS-R fine-tune (q,k,v,o,fc1,fc2 x 24 couches).
# --mode plain : SVD des poids. --mode white : SVD blanchie (SVD-LLM), covariance des entrees sur des clips d'entrainement hors validation :
# W ~ U_r S_r V_r^T L^-1 avec C = L L^T. Taux rho = parametres conserves : rang r = rho*m*n/(m+n).
# Log-probabilites de validation (3590 clips) au format de dump_val_xlsr.py (autocast BF16). Source en lecture seule.
import os,sys,csv,pickle,time,argparse,random
import numpy as np,torch,soundfile as sf,torch.nn.functional as F
from transformers import Wav2Vec2ForCTC, Wav2Vec2Config
S='/workspace/zindi'
ap=argparse.ArgumentParser(); ap.add_argument('--ckpt',default=S+'/runs/xlsr_ext/best.pt'); ap.add_argument('--mode',required=True,choices=['plain','white'])
ap.add_argument('--rhos',required=True); ap.add_argument('--gpu',type=int,default=0); ap.add_argument('--calib',type=int,default=128); ap.add_argument('--seed',type=int,default=20261205)
a=ap.parse_args()
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
dev=torch.device('cuda',a.gpu)
ck=torch.load(a.ckpt,map_location='cpu',weights_only=False); voc=ck['vocab']
cfg=Wav2Vec2Config.from_dict(ck['config']); m=Wav2Vec2ForCTC(cfg); m.load_state_dict(ck['model']); del ck; m=m.to(dev).eval()
PATHS=[('attention','q_proj'),('attention','k_proj'),('attention','v_proj'),('attention','out_proj'),('feed_forward','intermediate_dense'),('feed_forward','output_dense')]
T=[('%d.%s'%(i,c),getattr(getattr(l,p),c)) for i,l in enumerate(m.wav2vec2.encoder.layers) for p,c in PATHS]
print('matrices',len(T),sorted({tuple(L.weight.shape) for _,L in T}),flush=True)
def readw(path):
    w,sr=sf.read(path,dtype='float32')
    if w.ndim>1: w=w.mean(1)
    assert sr==16000
    w=(w-w.mean())/np.sqrt(w.var()+1e-7)
    return torch.from_numpy(np.ascontiguousarray(w,dtype=np.float32))[None]
rows=lambda f: list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
C={}; N={}
if a.mode=='white':
    cand=[r for r in rows('Train_reliable') if r['recommended_validation']!='1' and float(r['duration'])<=20]
    random.Random(a.seed).shuffle(cand); cal=cand[:a.calib]
    for n,L in T: C[n]=torch.zeros(L.in_features,L.in_features,dtype=torch.float64,device=dev); N[n]=0
    hs=[]
    for n,L in T:
        def hk(mod,inp,n=n):
            x=inp[0].detach().reshape(-1,inp[0].shape[-1]).float(); C[n]+=(x.T@x).double(); N[n]+=x.shape[0]
        hs.append(L.register_forward_pre_hook(hk))
    with torch.no_grad():
        for r in cal: m(input_values=readw(S+'/data/'+r['audio_path']).to(dev))
    for h in hs: h.remove()
    print('calibration clips',len(cal),'heures %.2f'%(sum(float(r['duration']) for r in cal)/3600),'trames',N[T[0][0]],flush=True)
FAC={}; ORIG={}; t0=time.time()
with torch.no_grad():
    for n,L in T:
        W=L.weight.detach().double(); ORIG[n]=L.weight.detach().clone()
        if a.mode=='plain':
            U,Sv,Vh=torch.linalg.svd(W,full_matrices=False); R=Vh
        else:
            Cn=C.pop(n)/N[n]; Cn=Cn+1e-4*Cn.diagonal().mean()*torch.eye(Cn.shape[0],dtype=torch.float64,device=dev)
            Lc=torch.linalg.cholesky(Cn)
            U,Sv,Vh=torch.linalg.svd(W@Lc,full_matrices=False)
            R=torch.linalg.solve_triangular(Lc,Vh,upper=False,left=False)
        FAC[n]=((U*Sv).float(),R.float(),(Sv**2).double())
    n0=T[4][0]; A,R,_=FAC[n0]; err=float((A@R-ORIG[n0]).abs().max()/ORIG[n0].abs().max())
print('svd',a.mode,len(FAC),'matrices %.0fs'%(time.time()-t0),'erreur_reconstruction_rang_plein %.2e'%err,flush=True)
lin_tot=sum(L.weight.numel() for _,L in T); all_tot=sum(p.numel() for p in m.parameters())
items=[('general',r) for r in rows('Train_reliable') if r['recommended_validation']=='1']+[('religieux',r) for r in rows('Train_religious') if r['book']=='JDG']
tag='p' if a.mode=='plain' else 'w'
for rho in [float(x) for x in a.rhos.split(',')]:
    kept=0; en=[]
    with torch.no_grad():
        for n,L in T:
            A,R,e=FAC[n]; mo,ni=L.weight.shape; r=min(R.shape[0],max(1,int(round(rho*mo*ni/(mo+ni)))))
            L.weight.copy_(A[:,:r]@R[:r]); kept+=r*(mo+ni); en.append(float(e[:r].sum()/e.sum()))
    en=np.array(en)
    print('RHO',a.mode,rho,'parametres_lineaires %.1fM / %.1fM'%(kept/1e6,lin_tot/1e6),'modele_total %.1fM / %.1fM'%((all_tot-lin_tot+kept)/1e6,all_tot/1e6),'energie_moy %.4f min %.4f'%(en.mean(),en.min()),flush=True)
    out=[]; t1=time.time()
    with torch.no_grad():
        for g,r in items:
            x=readw(S+'/data/'+r['audio_path']).to(dev)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                lg=m(input_values=x).logits
            lp=F.log_softmax(lg[0].float(),-1).cpu().numpy().astype(np.float16)
            out.append(dict(id=r['id'],group=g,ref=r['transcription'] or '',dur=float(r['duration']),lp=lp))
    f=S+'/lm/val_logprobs_xlsr_svd%s%d.pkl'%(tag,int(round(rho*100)))
    pickle.dump({'vocab':voc,'items':out,'svd':dict(mode=a.mode,rho=rho,energie_moy=float(en.mean()))},open(f+'.tmp','wb')); os.replace(f+'.tmp',f)
    print('ecrit',f,'%.0fs'%(time.time()-t1),flush=True)
    with torch.no_grad():
        for n,L in T: L.weight.copy_(ORIG[n])
print('FIN_SVD',flush=True)
