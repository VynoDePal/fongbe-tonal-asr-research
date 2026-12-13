# FonW2V, sondes tonales, passe 1 : segments syllabiques par alignement force CTC (texte sans tons) avec le
# W2V-BERT CTC (runs/w2v/best.pt, lecture seule). Les memes segments servent a tous les encodeurs compares.
import os, sys, csv, json, time, pickle, argparse
import numpy as np, torch, soundfile as sf
from torch.utils.data import Dataset, DataLoader
S='/workspace/zindi'; sys.path.insert(0,S+'/official'); sys.path.insert(0,S+'/scripts')
from syllabify import syllabify
from probe_lib import syl_struct, align
from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertConfig, SeamlessM4TFeatureExtractor
ap=argparse.ArgumentParser()
ap.add_argument('--split',required=True); ap.add_argument('--set',choices=['A','val'],required=True)
ap.add_argument('--part',type=int,default=0); ap.add_argument('--parts',type=int,default=1)
ap.add_argument('--limit',type=int,default=0); ap.add_argument('--out',required=True)
ap.add_argument('--enc',default=S+'/runs/w2v/best.pt'); ap.add_argument('--workers',type=int,default=4)
a=ap.parse_args()
if os.path.exists(a.out): sys.exit('sortie deja presente : '+a.out)
dev=torch.device('cuda',0)
def log(*x): print(time.strftime('%H:%M:%S'),*x,flush=True)
voc=json.load(open(S+'/scripts/vocab_b1.json'))['symbols']; sym2id={s:i for i,s in enumerate(voc)}
INFO={}
for f in ('Train_reliable','Train_religious'):
    for r in csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')):
        INFO[r['id']]=(S+'/data/'+r['audio_path'],r['transcription'] or '',r['speaker_id'])
SPL=json.load(open(a.split))
if a.set=='val':
    lst=[(c['id'],c['split'],c['group'],c['unit']) for c in SPL['val'] if c['split'] in ('tune','test')]
else:
    lst=[(i,'train','A',INFO[i][2]) for i in SPL['probe_A']]
if a.limit: lst=lst[::max(1,len(lst)//a.limit)][:a.limit]
lst=lst[a.part::a.parts]
items=[]; bad=0; empty=0
for cid,sp,g,u in lst:
    path,ref,_=INFO[cid]; st=syl_struct(ref,sym2id)
    if not st['pos']: empty+=1; continue
    if ' '.join(b+d for b,d in zip(st['bases'],st['digits']))!=syllabify(ref): bad+=1
    items.append(dict(id=cid,split=sp,group=g,unit=u,path=path,ids=st['ids'],pos=st['pos'],cls=st['cls'],nsyl=len(st['cls'])))
log('ensemble',a.set,'partie',a.part,'/',a.parts,'clips',len(items),'vides',empty,'decoupage different',bad)
FE=SeamlessM4TFeatureExtractor.from_pretrained(S+'/model/w2v-bert-2.0')
class DS(Dataset):
    def __len__(s): return len(items)
    def __getitem__(s,i):
        w,sr=sf.read(items[i]['path'],dtype='float32')
        if w.ndim>1: w=w.mean(1)
        assert sr==16000
        x=FE(w,sampling_rate=16000,padding=False,return_tensors='np',return_attention_mask=False)['input_features'][0]
        return torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32)),i,len(w)
ck=torch.load(a.enc,map_location='cpu',weights_only=False); cfg=Wav2Vec2BertConfig.from_dict(ck['config'])
m=Wav2Vec2BertForCTC(cfg); m.load_state_dict(ck['model']); del ck
m.to(dev).eval()
stt=dict(echec=0); t0=time.time()
with torch.inference_mode():
    for k,(x,i,n) in enumerate(DataLoader(DS(),batch_size=None,shuffle=False,num_workers=a.workers)):
        it=items[int(i)]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            o=m(input_features=x[None].to(dev))
        lp=torch.log_softmax(o.logits[0].float(),-1).cpu()
        it['T_w']=int(lp.shape[0]); it['n']=int(n)
        r=align(lp,dict(ids=it['ids'],pos=it['pos']))
        it['seg']=r
        if not r: stt['echec']+=1
        del it['ids'],it['pos']
        if k%1000==0: log('clip',k,'/',len(items),'%.0fs'%(time.time()-t0))
stt.update(clips=len(items),vides=empty,decoupage_different=bad,syllabes=sum(it['nsyl'] for it in items if it['seg']),duree_s=round(time.time()-t0))
pickle.dump(dict(set=a.set,part=a.part,parts=a.parts,items=items,stats=stt),open(a.out,'wb'))
print('FIN_ALIGN',a.set,a.part,json.dumps(stt),flush=True)
