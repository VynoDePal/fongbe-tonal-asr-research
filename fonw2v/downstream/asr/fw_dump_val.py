# Probabilites CTC de validation (format lm/val_logprobs.pkl) pour un checkpoint OmniSC (fw_train_ft.py ou train_omsc.py).
# Audio brut si le checkpoint a ete entraine avec --no-norm. Usage : fw_dump_val.py ckpt sortie.pkl [limite]. Refuse d'ecraser.
import os,sys,csv,pickle,torch,numpy as np,soundfile as sf,torch.nn.functional as F
S='/workspace/zindi'; sys.path.insert(0,S+'/scripts'); sys.path.insert(0,S+'/official')
from omni_sc import OmniSC
OUT=sys.argv[2]; LIM=int(sys.argv[3]) if len(sys.argv)>3 else 0
if os.path.exists(OUT): sys.exit('sortie deja presente : '+OUT)
ck=torch.load(sys.argv[1],map_location='cpu',weights_only=False); voc=ck['vocab']; o=ck['omni_sc']; nonorm=bool(ck['args'].get('no_norm',False))
print('pas',ck.get('step'),'general',ck.get('general'),'religieux',ck.get('religious'),'audio_brut',nonorm,flush=True)
m=OmniSC(len(voc),o['n_syl'],taps=o['taps'],syl_taps=o['syl_taps'],char_head=o['char_head'],cond=o['cond'],drop=0.0,mask_prob=0.0)
m.load_state_dict(ck['model']); del ck; m=m.cuda().eval()
def rows(f): return list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
items=[('general',r) for r in rows('Train_reliable') if r['recommended_validation']=='1']+[('religieux',r) for r in rows('Train_religious') if r['book']=='JDG']
if LIM: items=items[:LIM]
out=[]
with torch.no_grad():
    for j,(g,r) in enumerate(items):
        w,sr=sf.read(S+'/data/'+r['audio_path'],dtype='float32')
        if w.ndim>1: w=w.mean(1)
        w=torch.from_numpy(w)
        if not nonorm: w=(w-w.mean())/(w.std()+1e-7)
        lg,fl=m(w[None].cuda(),torch.tensor([len(w)]).cuda())
        lp=F.log_softmax(lg[0,:int(fl[0])].float(),-1).cpu().numpy().astype(np.float16)
        out.append(dict(id=r['id'],group=g,ref=r['transcription'] or '',dur=float(r['duration']),lp=lp))
        if j%500==0: print('fait',j,len(items),flush=True)
pickle.dump({'vocab':voc,'items':out},open(OUT+'.tmp','wb')); os.replace(OUT+'.tmp',OUT)
print('FIN',len(out))
