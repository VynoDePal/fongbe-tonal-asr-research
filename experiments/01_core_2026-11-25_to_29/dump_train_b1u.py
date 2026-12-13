# Probabilites CTC (FP32, GPU) du CTC 300M B1U sur les memes 1000 clips d'entrainement que dump_train_w2v.py (graine 0).
import sys,csv,pickle,random,torch,numpy as np,soundfile as sf,torch.nn.functional as F
S='/workspace/zindi'; sys.path.insert(0,S+'/scripts')
from ctc_model import CTCModel
ck=torch.load(sys.argv[1],map_location='cpu',weights_only=False); voc=ck['vocab']; arch=ck.get('arch') or {}
m=CTCModel(len(voc),drop=0.0,mask_prob=0.0,**arch); m.load_state_dict(ck['model']); del ck; m=m.cuda().eval()
rows=lambda f: list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
rel=[r for r in rows('Train_reliable') if r['recommended_validation']!='1' and float(r['duration'])<=30]
bib=[r for r in rows('Train_religious') if r['book']!='JDG' and float(r['duration'])<=30]
rg=random.Random(0)
items=[('general',r) for r in rg.sample(rel,700)]+[('religieux',r) for r in rg.sample(bib,300)]
out=[]
with torch.no_grad():
    for j,(g,r) in enumerate(items):
        w,sr=sf.read(S+'/data/'+r['audio_path'],dtype='float32')
        if w.ndim>1: w=w.mean(1)
        w=torch.from_numpy(w); w=(w-w.mean())/(w.std()+1e-7)
        lg,fl=m(w[None].cuda(),torch.tensor([len(w)]).cuda())
        lp=F.log_softmax(lg[0,:int(fl[0])].float(),-1).cpu().numpy().astype(np.float16)
        out.append(dict(id=r['id'],group=g,ref=r['transcription'] or '',dur=float(r['duration']),lp=lp))
        if j%250==0: print('fait',j,len(items),flush=True)
pickle.dump({'vocab':voc,'items':out},open(sys.argv[2],'wb'))
print('FIN',len(out))
