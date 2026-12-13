import os, sys, csv, json, argparse
import torch, torch.nn.functional as F, soundfile as sf
from torch.utils.data import Dataset, DataLoader
S='/workspace/zindi'
sys.path.insert(0,S+'/scripts'); sys.path.insert(0,S+'/official')
from ctc_model import CTCModel
from syllabify import tonal_target
from score import tokens, _distance, _base_tone
ap=argparse.ArgumentParser(); ap.add_argument('--part',type=int); ap.add_argument('--parts',type=int,default=2); ap.add_argument('--out')
a=ap.parse_args()
dev=torch.device('cuda',a.part)
ck=torch.load(S+'/runs/b1/best.pt',map_location='cpu',weights_only=False); voc=ck['vocab']; sym2id={s:i for i,s in enumerate(voc)}
m=CTCModel(len(voc),drop=0.0,mask_prob=0.0); m.load_state_dict(ck['model']); del ck; m=m.to(dev).eval()
rows=list(csv.DictReader(open(S+'/data/Train_uncertain.csv',encoding='utf-8-sig')))
rows=[r for i,r in enumerate(rows) if i%a.parts==a.part]
items=[dict(id=r['id'],proto=r['protocol'],dur=float(r['duration']),path=S+'/data/'+r['audio_path'],ref=r['transcription'] or '') for r in rows]
for it in items: it['ids']=[sym2id[c] for c in tonal_target(it['ref']) if c in sym2id]
class DS(Dataset):
    def __len__(s): return len(items)
    def __getitem__(s,i):
        w,sr=sf.read(items[i]['path'],dtype='float32')
        if w.ndim>1: w=w.mean(1)
        w=torch.from_numpy(w); w=(w-w.mean())/(w.std()+1e-7)
        return w,i
def collate(b):
    L=torch.tensor([len(x[0]) for x in b]); W=torch.zeros(len(b),int(L.max()))
    for j,x in enumerate(b): W[j,:len(x[0])]=x[0]
    return W,L,[x[1] for x in b]
order=sorted(range(len(items)),key=lambda i:items[i]['dur'])
batches=[];cur=[];mx=0.0
for i in order:
    d=items[i]['dur']
    if cur and max(mx,d)*(len(cur)+1)>300: batches.append(cur);cur=[];mx=0.0
    cur.append(i);mx=max(mx,d)
if cur: batches.append(cur)
f=open(a.out,'w',newline=''); wr=csv.writer(f); wr.writerow(['id','protocol','duration','ser','ser_base','ctc_per_tok','n_syl'])
done=0
with torch.no_grad():
    for W,L,ix in DataLoader(DS(),batch_sampler=batches,collate_fn=collate,num_workers=2):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            lg,fl=m(W.to(dev),L.to(dev))
        lp=F.log_softmax(lg.float(),-1).cpu(); am=lp.argmax(-1); flc=fl.cpu()
        for b,i in enumerate(ix):
            it=items[i]; s=[];prev=-1; n=int(flc[b])
            for k in am[b,:n].tolist():
                if k!=prev and k!=0: s.append(voc[k])
                prev=k
            hyp=' '.join(''.join(s).split())
            r=tokens(it['ref'],False); h=tokens(hyp,False)
            if not r or not it['ids']:
                wr.writerow([it['id'],it['proto'],it['dur'],'','','',0]); continue
            e=_distance(r,h); rb=[_base_tone(t)[0] for t in r]; hb=[_base_tone(t)[0] for t in h]
            T=torch.tensor(it['ids'])
            loss=F.ctc_loss(lp[b,:n][:,None],T[None],torch.tensor([n]),torch.tensor([len(T)]),blank=0,reduction='sum',zero_infinity=True).item()
            wr.writerow([it['id'],it['proto'],it['dur'],round(e/len(r),4),round(_distance(rb,hb)/len(r),4),round(loss/len(T),4),len(r)])
        done+=len(ix)
        if done%2000<len(ix): print('fait',done,'/',len(items),flush=True)
f.close(); print('FIN',flush=True)

