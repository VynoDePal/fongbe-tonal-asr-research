# RTF ajoute du Mini Tone Encoder sur UN thread CPU : lecture, mel/energie, F0 Praat, F0 autocorrelation, alignement force du
# top 1 (log-probabilites CTC deja disponibles en production), caracteristiques, prediction LR / LightGBM.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import sys,json,pickle,time,argparse,csv,collections
import numpy as np, soundfile as sf, torch
torch.set_num_threads(1)
try: torch.set_num_interop_threads(1)
except RuntimeError: pass
S='/workspace/zindi'; sys.path.insert(0,S+'/scripts'); sys.path.insert(0,S+'/official')
from tone_lib import mel_energy, f0_praat, f0_autocorr, clip_features, nframes
from probe_lib import syl_struct, align
import lightgbm as lgb
ap=argparse.ArgumentParser(); ap.add_argument('--models',required=True); ap.add_argument('--n',type=int,default=200); a=ap.parse_args()
MD=pickle.load(open(a.models,'rb')); s=MD['shift']; m=MD['margin']
GB={c:(d['cols'],lgb.Booster(model_str=d['model'])) for c,d in MD['gbm'].items()}
def lrp(d,X):
    Z=np.nan_to_num((X[:,d['cols']]-d['mu'])/d['sd'])@d['W']+d['b']; Z=Z-Z.max(1,keepdims=True); P=np.exp(Z); return P/P.sum(1,keepdims=True)
voc=json.load(open(S+'/scripts/vocab_b1.json'))['symbols']; sym2id={x:i for i,x in enumerate(voc)}
LP={x['id']:x['lp'] for x in pickle.load(open(S+'/lm/val_logprobs_w2v.pkl','rb'))['items']}
items=[c for c in pickle.load(open(S+'/diag_probe/val_meta.pkl','rb'))['items'] if c['split']=='test'][:a.n]
PATH={}
for f in ('Train_reliable','Train_religious'):
    for r in csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')): PATH[r['id']]=S+'/data/'+r['audio_path']
tm=collections.Counter(); aud=0.0; ns=0
for it in items:
    t0=time.perf_counter(); w,sr=sf.read(PATH[it['id']],dtype='float32')
    if w.ndim>1: w=w.mean(1)
    T=nframes(len(w)); aud+=len(w)/16000; t1=time.perf_counter(); tm['lecture']+=t1-t0
    M,E=mel_energy(w,T); t2=time.perf_counter(); tm['mel_energie']+=t2-t1
    fp,sp=f0_praat(w,T); t3=time.perf_counter(); tm['f0_praat']+=t3-t2
    fa,sa,_=f0_autocorr(w,T); t4=time.perf_counter(); tm['f0_autocorr']+=t4-t3
    Fm=np.concatenate([np.stack([fp,sp,fa,sa,E],1),M],1)
    seg=align(torch.log_softmax(torch.from_numpy(LP[it['id']].astype(np.float32)),-1),syl_struct(it['top'],sym2id)); t5=time.perf_counter(); tm['alignement']+=t5-t4
    if seg is None: continue
    X=clip_features(Fm,seg[0],seg[1],s,m); t6=time.perf_counter(); tm['caracteristiques']+=t6-t5; ns+=len(X)
    lrp(MD['lr']['D_all'],X); t7=time.perf_counter(); tm['LR_D_all']+=t7-t6
    lrp(MD['lr']['B_praat'],X); t8=time.perf_counter(); tm['LR_B_praat']+=t8-t7
    c,b=GB['D_all']; b.predict(X[:,c],num_threads=1); t9=time.perf_counter(); tm['GBM_D_all']+=t9-t8
R={k:round(v/aud,5) for k,v in tm.items()}
common=R['lecture']+R['mel_energie']+R['alignement']+R['caracteristiques']
tot=dict(D_all_LR=round(common+R['f0_praat']+R['f0_autocorr']+R['LR_D_all'],4),D_all_GBM=round(common+R['f0_praat']+R['f0_autocorr']+R['GBM_D_all'],4),B_praat_LR=round(common+R['f0_praat']+R['LR_B_praat'],4))
print('FIN_RTF',json.dumps(dict(clips=len(items),audio_s=round(aud,1),syllabes=ns,rtf_par_etape=R,rtf_ajoute=tot,marge_disponible=0.287)),flush=True)
