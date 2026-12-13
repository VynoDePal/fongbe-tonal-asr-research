# Probabilites CTC de validation (3590 clips) pour un checkpoint XLS-R (train_xlsr.py), format val_logprobs.pkl.
import sys,csv,pickle,torch,numpy as np,soundfile as sf,torch.nn.functional as F
from transformers import Wav2Vec2ForCTC, Wav2Vec2Config
S='/workspace/zindi'
ck=torch.load(sys.argv[1],map_location='cpu',weights_only=False); voc=ck['vocab']
print('pas',ck.get('step'),'general',ck.get('general'),'religieux',ck.get('religious'),flush=True)
cfg=Wav2Vec2Config.from_dict(ck['config']); m=Wav2Vec2ForCTC(cfg); m.load_state_dict(ck['model']); del ck; m=m.cuda().eval()
rows=lambda f: list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
items=[('general',r) for r in rows('Train_reliable') if r['recommended_validation']=='1']+[('religieux',r) for r in rows('Train_religious') if r['book']=='JDG']
out=[]
with torch.no_grad():
    for j,(g,r) in enumerate(items):
        w,sr=sf.read(S+'/data/'+r['audio_path'],dtype='float32')
        if w.ndim>1: w=w.mean(1)
        w=(w-w.mean())/np.sqrt(w.var()+1e-7)
        x=torch.from_numpy(np.ascontiguousarray(w,dtype=np.float32))[None].cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            lg=m(input_values=x).logits
        lp=F.log_softmax(lg[0].float(),-1).cpu().numpy().astype(np.float16)
        out.append(dict(id=r['id'],group=g,ref=r['transcription'] or '',dur=float(r['duration']),lp=lp))
        if j%500==0: print('fait',j,len(items),flush=True)
pickle.dump({'vocab':voc,'items':out},open(sys.argv[2],'wb'))
print('FIN',len(out))
