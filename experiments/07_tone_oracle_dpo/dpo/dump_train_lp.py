# Log-probabilites CTC d'avg70 (GPU, BF16, mode evaluation) sur les clips d'entrainement fiables, memes regles que train_rnnt.py
# (Train_reliable hors validation recommandee, Train_religious hors JDG, duree <= 30 s, alignement CTC faisable), par tranche.
import os,sys,csv,pickle,argparse,time
import numpy as np,torch,torch.nn.functional as F,soundfile as sf
from transformers import Wav2Vec2BertForCTC,Wav2Vec2BertConfig,SeamlessM4TFeatureExtractor
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from syllabify import tonal_target
ap=argparse.ArgumentParser(); ap.add_argument('--ckpt',required=True); ap.add_argument('--out',required=True)
ap.add_argument('--shard',type=int,default=0); ap.add_argument('--nshard',type=int,default=1); ap.add_argument('--max-utt',type=float,default=30); ap.add_argument('--limit',type=int,default=0)
a=ap.parse_args(); t0=time.time()
ck=torch.load(a.ckpt,map_location='cpu',weights_only=False); voc=ck['vocab']; sym2id={s:i for i,s in enumerate(voc)}
m=Wav2Vec2BertForCTC(Wav2Vec2BertConfig.from_dict(ck['config'])); m.load_state_dict(ck['model']); del ck; m=m.cuda().eval()
FE=SeamlessM4TFeatureExtractor.from_pretrained(S+'/model/w2v-bert-2.0')
def rows(f): return list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
def nframes(n): return (1+(n-400)//160)//2 if n>=400 else 0
def feasible(r):
    ids=[sym2id[c] for c in tonal_target(r['transcription'] or '') if c in sym2id]; rep=sum(1 for i in range(1,len(ids)) if ids[i]==ids[i-1])
    return len(ids)>0 and nframes(int(float(r['duration'])*16000))>=len(ids)+rep
items=[('general',r) for r in rows('Train_reliable') if r['recommended_validation']!='1']+[('religieux',r) for r in rows('Train_religious') if r['book']!='JDG']
n0=len(items); items=[(g,r) for g,r in items if float(r['duration'])<=a.max_utt and feasible(r)]; nf=len(items)
items=items[a.shard::a.nshard]
if a.limit: items=items[:a.limit]
print('clips',len(items),'tranche',a.shard,'/',a.nshard,'faisables',nf,'sur',n0,flush=True)
out=[]
with torch.inference_mode():
    for j,(g,r) in enumerate(items):
        w,sr=sf.read(S+'/data/'+r['audio_path'],dtype='float32')
        if w.ndim>1: w=w.mean(1)
        x=FE(w,sampling_rate=16000,padding=False,return_tensors='pt',return_attention_mask=False)['input_features'].cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16): lg=m(input_features=x).logits
        out.append(dict(id=r['id'],group=g,ref=r['transcription'] or '',dur=float(r['duration']),lp=F.log_softmax(lg[0].float(),-1).cpu().numpy().astype(np.float16)))
        if j%2000==0: print('fait',j,len(items),'%.0fs'%(time.time()-t0),flush=True)
pickle.dump({'vocab':voc,'items':out},open(a.out,'wb'))
print('FIN_DUMP',len(out),'%.0fs'%(time.time()-t0),flush=True)
