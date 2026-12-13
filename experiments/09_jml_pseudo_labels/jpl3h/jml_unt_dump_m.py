# Log-probabilites CTC en FP32 strict (sans autocast ni TF32) sur les clips JML non transcrits, pour le pseudo-etiquetage a3h.
# --kind sc : w2v-BERT InterCTC + Self-Conditioned CTC (scctc.py, runs/avgsc3h/best.pt) ; --kind xlsr : XLS-R prolonge (runs/xlsr_ext/best.pt).
# Meme ordre et memes shards que jml_unt_dump_w2v.py ; ecriture atomique, un shard deja ecrit est saute (reprise possible).
import os,sys,csv,pickle,argparse,time
import numpy as np,torch,soundfile as sf,torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
S='/workspace/zindi'; sys.path.insert(0,S+'/scripts')
ap=argparse.ArgumentParser()
ap.add_argument('--kind',required=True,choices=['sc','xlsr']); ap.add_argument('--ckpt',default='')
ap.add_argument('--outdir',required=True); ap.add_argument('--gpu',type=int,default=0); ap.add_argument('--parts',type=int,default=2)
ap.add_argument('--shards',type=int,default=16); ap.add_argument('--csv',required=True); ap.add_argument('--limit',type=int,default=0)
ap.add_argument('--workers',type=int,default=3)
a=ap.parse_args()
if not a.ckpt: a.ckpt=S+('/runs/avgsc3h/best.pt' if a.kind=='sc' else '/runs/xlsr_ext/best.pt')
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
R=list(csv.DictReader(open(a.csv,encoding='utf-8'))); R.sort(key=lambda r:r['id'])
if a.limit: R=R[:a.limit]
os.makedirs(a.outdir,exist_ok=True)
FE=None
class DS(Dataset):
    def __init__(s,rows): s.rows=rows
    def __len__(s): return len(s.rows)
    def __getitem__(s,i):
        global FE
        r=s.rows[i]; w,sr=sf.read(r['audio_path'],dtype='float32')
        if w.ndim>1: w=w.mean(1)
        assert sr==16000
        if a.kind=='xlsr':
            w=(w-w.mean())/np.sqrt(w.var()+1e-7)
            return torch.from_numpy(np.ascontiguousarray(w,dtype=np.float32))[None],i
        if FE is None:
            from transformers import SeamlessM4TFeatureExtractor
            FE=SeamlessM4TFeatureExtractor.from_pretrained(S+'/model/w2v-bert-2.0')
        return FE(w,sampling_rate=16000,padding=False,return_tensors='pt',return_attention_mask=False)['input_features'],i
ck=torch.load(a.ckpt,map_location='cpu',weights_only=False); voc=ck['vocab']; step=ck.get('step')
if a.kind=='sc':
    import scctc
    from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertConfig
    cfg=Wav2Vec2BertConfig.from_dict(ck['config']); m=Wav2Vec2BertForCTC(cfg); scctc.from_config(m); assert getattr(cfg,'sc_taps',None)
    KEY='input_features'
else:
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Config
    cfg=Wav2Vec2Config.from_dict(ck['config']); m=Wav2Vec2ForCTC(cfg)
    KEY='input_values'
m.load_state_dict(ck['model']); del ck
dev=torch.device('cuda',a.gpu); m=m.to(dev).eval()
print('kind',a.kind,'ckpt',a.ckpt,'pas',step,'clips',len(R),'dtype',next(m.parameters()).dtype,flush=True)
t0=time.time()
for k in [k for k in range(a.shards) if k%a.parts==a.gpu]:
    f=a.outdir+'/lp_%02d.pkl'%k
    if os.path.exists(f): continue
    rows=R[k::a.shards]; out=[None]*len(rows)
    kw=dict(num_workers=a.workers,prefetch_factor=4) if a.workers else {}
    with torch.inference_mode():
        for x,i in DataLoader(DS(rows),batch_size=None,shuffle=False,**kw):
            lg=m(**{KEY:x.to(dev)}).logits
            lp=F.log_softmax(lg[0].float(),-1).cpu().numpy().astype(np.float16)
            r=rows[i]
            if a.kind=='sc': out[i]=dict(id=r['id'],protocol=r['protocol'],speaker=r['speaker_id'],dur=float(r['duration']),ref=r['transcription'] or '',lp=lp)
            else: out[i]=dict(id=r['id'],lp=lp)
    pickle.dump({'vocab':voc,'ckpt':a.ckpt,'step':step,'precision':'fp32','items':out},open(f+'.tmp','wb')); os.replace(f+'.tmp',f)
    print('shard',k,len(rows),'%.0fs'%(time.time()-t0),flush=True)
print('FIN_DUMP %.0fs'%(time.time()-t0),flush=True)
