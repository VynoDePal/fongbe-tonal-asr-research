# Log-probabilites CTC d'avg70 (GPU, BF16) sur un echantillon de clips d'entrainement fiables (hors validation).
import os,sys,csv,pickle,random,argparse,time
import numpy as np,torch,torch.nn.functional as F,soundfile as sf
from transformers import Wav2Vec2BertForCTC,Wav2Vec2BertConfig,SeamlessM4TFeatureExtractor
S='/workspace/zindi'
ap=argparse.ArgumentParser(); ap.add_argument('--ckpt',required=True); ap.add_argument('--out',required=True)
ap.add_argument('--n-gen',type=int,default=1400); ap.add_argument('--n-rel',type=int,default=600); ap.add_argument('--seed',type=int,default=20261202)
a=ap.parse_args(); t0=time.time()
ck=torch.load(a.ckpt,map_location='cpu',weights_only=False); voc=ck['vocab']
m=Wav2Vec2BertForCTC(Wav2Vec2BertConfig.from_dict(ck['config'])); m.load_state_dict(ck['model']); del ck; m=m.cuda().eval()
FE=SeamlessM4TFeatureExtractor.from_pretrained(S+'/model/w2v-bert-2.0')
def rows(f): return list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
gen=[r for r in rows('Train_reliable') if r['recommended_validation']!='1' and float(r['duration'])<=30 and (r['transcription'] or '').strip()]
rel=[r for r in rows('Train_religious') if r['book']!='JDG' and float(r['duration'])<=30 and (r['transcription'] or '').strip()]
rng=random.Random(a.seed)
items=[('general',r) for r in rng.sample(gen,a.n_gen)]+[('religieux',r) for r in rng.sample(rel,a.n_rel)]
out=[]
with torch.inference_mode():
    for j,(g,r) in enumerate(items):
        w,sr=sf.read(S+'/data/'+r['audio_path'],dtype='float32')
        if w.ndim>1: w=w.mean(1)
        x=FE(w,sampling_rate=16000,padding=False,return_tensors='pt',return_attention_mask=False)['input_features'].cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16): lg=m(input_features=x).logits
        out.append(dict(id=r['id'],group=g,ref=r['transcription'] or '',dur=float(r['duration']),lp=F.log_softmax(lg[0].float(),-1).cpu().numpy().astype(np.float16)))
        if j%500==0: print('fait',j,len(items),'%.0fs'%(time.time()-t0),flush=True)
pickle.dump({'vocab':voc,'items':out,'meta':{'pool_general':len(gen),'pool_religieux':len(rel)}},open(a.out,'wb'))
print('FIN_DUMP',len(out),'pool',len(gen),len(rel),'%.0fs'%(time.time()-t0),flush=True)
