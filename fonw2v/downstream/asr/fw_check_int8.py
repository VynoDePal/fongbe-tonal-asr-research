# Controle de l'export INT8 FonW2V : load == load_lowmem (identite), et INT8 contre FP32 (CPU) sur n clips de validation generale.
# Usage : fw_check_int8.py ckpt sysdir n
import os,sys,csv,json
import numpy as np,torch,torch.nn.functional as F,soundfile as sf
torch.set_num_threads(4)
HERE=os.path.dirname(os.path.abspath(__file__)); S='/workspace/zindi'
sys.path.insert(0,HERE); sys.path.insert(0,S+'/scripts')
import fw_int8 as X
from omni_sc import OmniSC
CK,D,N=sys.argv[1],sys.argv[2],int(sys.argv[3])
ck=torch.load(CK,map_location='cpu',weights_only=False); o=ck['omni_sc']; voc=ck['vocab']; nonorm=bool(ck['args'].get('no_norm',False))
m=OmniSC(len(voc),o['n_syl'],taps=o['taps'],syl_taps=o['syl_taps'],char_head=o['char_head'],cond=o['cond'],drop=0.0,mask_prob=0.0); m.load_state_dict(ck['model']); m.eval(); del ck
assert json.load(open(os.path.join(D,'vocab.json'),encoding='utf-8'))==voc
q1=X.load(D); q2=X.load_lowmem(D)
rows=[r for r in csv.DictReader(open(S+'/data/Train_reliable.csv',encoding='utf-8-sig')) if r['recommended_validation']=='1'][:N]
def greedy(lp):
    am=lp.argmax(-1).tolist(); s=[]; prev=-1
    for i in am:
        if i!=prev and i!=0: s.append(voc[i])
        prev=i
    return ' '.join(''.join(s).split())
dlow=0.0; same=0; dmean=[]; dmax=0.0
with torch.inference_mode():
    for r in rows:
        w,sr=sf.read(S+'/data/'+r['audio_path'],dtype='float32')
        if w.ndim>1: w=w.mean(1)
        x=torch.from_numpy(w if nonorm else (w-w.mean())/np.sqrt(w.var()+1e-7))[None]
        lg,fl=m(x,torch.tensor([x.shape[1]])); lf=F.log_softmax(lg[0,:int(fl[0])].float(),-1)
        a=X.logprobs(q1,w); b=X.logprobs(q2,w)
        dlow=max(dlow,float((a-b).abs().max())); same+=int(greedy(a)==greedy(lf))
        pf=lf.exp(); pa=a.exp(); dmean.append(float((pf-pa).abs().sum(-1).mean())); dmax=max(dmax,float((pf-pa).abs().max()))
res=dict(clips=len(rows),lowmem_ecart_max=dlow,glouton_identique_pct=round(100*same/len(rows),1),ecart_proba_L1_moyen=round(float(np.mean(dmean)),4),ecart_proba_max=round(dmax,4),audio_brut=nonorm)
print('CONTROLE_INT8',json.dumps(res),flush=True)
if dlow>1e-4: print('LOWMEM_DIFFERENT'); sys.exit(2)
