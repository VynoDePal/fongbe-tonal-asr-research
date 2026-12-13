# Log-probabilites CTC en FP32 strict (sans autocast ni TF32) d'un checkpoint w2v-BERT sur les incertaines dont l'id figure dans --ids.
# Meme format que unc_dump_w2v.py (shards lp_XX.pkl, ecriture atomique, reprise possible).
import os,sys,csv,pickle,argparse,time
import numpy as np,torch,soundfile as sf,torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
S='/workspace/zindi'
ap=argparse.ArgumentParser()
ap.add_argument('--ckpt',required=True); ap.add_argument('--ids',required=True); ap.add_argument('--outdir',required=True)
ap.add_argument('--gpu',type=int,default=0); ap.add_argument('--parts',type=int,default=2); ap.add_argument('--shards',type=int,default=16)
ap.add_argument('--workers',type=int,default=3)
a=ap.parse_args()
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
keep={r['id'] for r in csv.DictReader(open(a.ids,encoding='utf-8'))}
val_spk={r['speaker_id'] for r in csv.DictReader(open(S+'/data/Train_reliable.csv',encoding='utf-8-sig')) if r['recommended_validation']=='1'}
R=[r for r in csv.DictReader(open(S+'/data/Train_uncertain.csv',encoding='utf-8-sig')) if r['id'] in keep and r['speaker_id'] not in val_spk]
R.sort(key=lambda r:r['id'])
os.makedirs(a.outdir,exist_ok=True)
FE=None
class DS(Dataset):
    def __init__(s,rows): s.rows=rows
    def __len__(s): return len(s.rows)
    def __getitem__(s,i):
        global FE
        if FE is None:
            from transformers import SeamlessM4TFeatureExtractor
            FE=SeamlessM4TFeatureExtractor.from_pretrained(S+'/model/w2v-bert-2.0')
        r=s.rows[i]; w,sr=sf.read(S+'/data/'+r['audio_path'],dtype='float32')
        if w.ndim>1: w=w.mean(1)
        assert sr==16000
        return FE(w,sampling_rate=16000,padding=False,return_tensors='pt',return_attention_mask=False)['input_features'],i
from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertConfig
ck=torch.load(a.ckpt,map_location='cpu',weights_only=False); voc=ck['vocab']; step=ck.get('step')
cfg=Wav2Vec2BertConfig.from_dict(ck['config']); m=Wav2Vec2BertForCTC(cfg); m.load_state_dict(ck['model']); del ck
dev=torch.device('cuda',a.gpu); m=m.to(dev).eval()
print('ckpt',a.ckpt,'ids demandes',len(keep),'clips',len(R),'dtype',next(m.parameters()).dtype,flush=True)
t0=time.time()
for k in [k for k in range(a.shards) if k%a.parts==a.gpu]:
    f=a.outdir+'/lp_%02d.pkl'%k
    if os.path.exists(f): continue
    rows=R[k::a.shards]; out=[None]*len(rows)
    kw=dict(num_workers=a.workers,prefetch_factor=4) if a.workers else {}
    with torch.inference_mode():
        for x,i in DataLoader(DS(rows),batch_size=None,shuffle=False,**kw):
            lg=m(input_features=x.to(dev)).logits
            lp=F.log_softmax(lg[0].float(),-1).cpu().numpy().astype(np.float16)
            r=rows[i]; out[i]=dict(id=r['id'],protocol=r['protocol'],speaker=r['speaker_id'],dur=float(r['duration']),ref=r['transcription'] or '',lp=lp)
    pickle.dump({'vocab':voc,'ckpt':a.ckpt,'step':step,'precision':'fp32','items':out},open(f+'.tmp','wb')); os.replace(f+'.tmp',f)
    print('shard',k,len(rows),'%.0fs'%(time.time()-t0),flush=True)
print('FIN_DUMP %.0fs'%(time.time()-t0),flush=True)
