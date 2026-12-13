# Probabilites CTC (FP32, GPU) de w2v-BERT sur 1000 clips d entrainement tires au hasard (700 fiables + 300 Bible hors JDG).
import sys,csv,pickle,random,torch,numpy as np,soundfile as sf,torch.nn.functional as F
from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertConfig, SeamlessM4TFeatureExtractor
S='/workspace/zindi'
ck=torch.load(sys.argv[1],map_location='cpu',weights_only=False); voc=ck['vocab']
cfg=Wav2Vec2BertConfig.from_dict(ck['config']); m=Wav2Vec2BertForCTC(cfg); m.load_state_dict(ck['model']); del ck; m=m.cuda().eval()
FE=SeamlessM4TFeatureExtractor.from_pretrained(S+'/model/w2v-bert-2.0')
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
        x=FE(w,sampling_rate=16000,padding=False,return_tensors='pt',return_attention_mask=False)['input_features'].cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            lg=m(input_features=x).logits
        lp=F.log_softmax(lg[0].float(),-1).cpu().numpy().astype(np.float16)
        out.append(dict(id=r['id'],group=g,ref=r['transcription'] or '',dur=float(r['duration']),lp=lp))
        if j%250==0: print('fait',j,len(items),flush=True)
pickle.dump({'vocab':voc,'items':out},open(sys.argv[2],'wb'))
print('FIN',len(out))
