# Extraction gelee W2V-BERT (runs/w2v/best.pt) : etats caches des couches LAYERS moyennes par syllabe, segments
# donnes par alignement force CTC (meme passe) sur le texte sans tons. Val : reference ET top 1 CTC+KenLM (aucune reference
# utilisee pour les segments du top 1). Ensemble de confirmation jamais extrait.
import os, sys, csv, json, time, pickle, argparse
import numpy as np, torch, soundfile as sf
from torch.utils.data import Dataset, DataLoader
S='/workspace/zindi'; sys.path.insert(0,S+'/official'); sys.path.insert(0,S+'/scripts')
from syllabify import syllabify
from probe_lib import LAYERS, syl_struct, align
from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertConfig, SeamlessM4TFeatureExtractor
ap=argparse.ArgumentParser()
ap.add_argument('--set',choices=['A','B','val'],required=True); ap.add_argument('--split',default=S+'/diag_probe/split.json')
ap.add_argument('--out',required=True); ap.add_argument('--limit',type=int,default=0); ap.add_argument('--enc',default=S+'/runs/w2v/best.pt')
ap.add_argument('--nb',default=S+'/diag_wnb/nb_all.pkl'); ap.add_argument('--workers',type=int,default=6)
a=ap.parse_args()
dev=torch.device('cuda',0); torch.backends.cuda.matmul.allow_tf32=False
def log(*x): print(time.strftime('%H:%M:%S'),*x,flush=True)
voc=json.load(open(S+'/scripts/vocab_b1.json'))['symbols']; sym2id={s:i for i,s in enumerate(voc)}
INFO={}
for f in ('Train_reliable','Train_religious','Train_uncertain'):
    for r in csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')): INFO[r['id']]=(S+'/data/'+r['audio_path'],r['transcription'] or '')
SPL=json.load(open(a.split))
if a.set=='val':
    lst=[(c['id'],c['split'],c['group']) for c in SPL['val'] if c['split'] in ('tune','test')]
    if a.limit:
        q=max(1,a.limit//4); sel=[]
        for s in ('tune','test'):
            for g in ('general','religieux'): sel+=[x for x in lst if x[1]==s and x[2]==g][:q]
        lst=sel
    NBT={}
    for x in pickle.load(open(a.nb,'rb'))['items']:
        for h in x['hyps']:
            if h.get('rank32',-1)==0: NBT[x['id']]=h['text']
else:
    lst=[(i,'train',a.set) for i in SPL['probe_'+a.set]]
    if a.limit: lst=lst[:a.limit]
items=[]; nref=0; ntop=0; bad=0
for cid,sp,g in lst:
    path,ref=INFO[cid]; st=syl_struct(ref,sym2id)
    if ' '.join(b+d for b,d in zip(st['bases'],st['digits']))!=syllabify(ref): bad+=1
    it=dict(id=cid,split=sp,group=g,path=path,ref=ref,ref_st=st,ref_off=nref); nref+=len(st['bases'])
    if a.set=='val':
        top=NBT[cid]; tt=syl_struct(top,sym2id)
        if ' '.join(b+d for b,d in zip(tt['bases'],tt['digits']))!=syllabify(top): bad+=1
        it.update(top=top,top_st=tt,top_off=ntop); ntop+=len(tt['bases'])
    items.append(it)
log('ensemble',a.set,'clips',len(items),'syllabes ref',nref,'top',ntop,'decoupage different du officiel',bad)
FE=SeamlessM4TFeatureExtractor.from_pretrained(S+'/model/w2v-bert-2.0')
class DS(Dataset):
    def __len__(s): return len(items)
    def __getitem__(s,i):
        w,sr=sf.read(items[i]['path'],dtype='float32')
        if w.ndim>1: w=w.mean(1)
        assert sr==16000
        x=FE(w,sampling_rate=16000,padding=False,return_tensors='np',return_attention_mask=False)['input_features'][0]
        return torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32)),i
ck=torch.load(a.enc,map_location='cpu',weights_only=False); cfg=Wav2Vec2BertConfig.from_dict(ck['config'])
m=Wav2Vec2BertForCTC(cfg); m.load_state_dict(ck['model']); log('encodeur gele pas',ck.get('step')); del ck
m.to(dev).eval()
for p in m.parameters(): p.requires_grad_(False)
REF=np.lib.format.open_memmap(a.out+'_ref.npy',mode='w+',dtype=np.float16,shape=(max(1,nref),len(LAYERS),1024))
TOP=np.lib.format.open_memmap(a.out+'_top.npy',mode='w+',dtype=np.float16,shape=(max(1,ntop),len(LAYERS),1024)) if a.set=='val' else None
LPREF={x['id']:x['lp'] for x in pickle.load(open(S+'/lm/val_logprobs_w2v.pkl','rb'))['items']} if a.set=='val' else {}
stt=dict(echec_ref=0,echec_top=0,controle_clips=0,controle_argmax=0.0,ecart_lm_head=0.0); t0=time.time()
with torch.inference_mode():
    for k,(x,i) in enumerate(DataLoader(DS(),batch_size=None,shuffle=False,num_workers=a.workers)):
        it=items[i]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            o=m(input_features=x[None].to(dev),output_hidden_states=True)
            hs=o.hidden_states
            if k<3: stt['ecart_lm_head']=max(stt['ecart_lm_head'],float((m.lm_head(hs[-1])[0].float()-o.logits[0].float()).abs().max()))
        assert len(hs)==25
        lp=torch.log_softmax(o.logits[0].float(),-1).cpu()
        if it['id'] in LPREF and stt['controle_clips']<50:
            ref=LPREF[it['id']]
            if ref.shape[0]==lp.shape[0]: stt['controle_clips']+=1; stt['controle_argmax']+=float((lp.argmax(-1).numpy()==ref.argmax(-1)).mean())
        H=torch.stack([hs[l][0] for l in LAYERS]).float(); cs=torch.cat([H.new_zeros(len(LAYERS),1,H.shape[-1]),H.cumsum(1)],1)
        def pool(seg):
            A_=torch.tensor(seg[0],device=dev); B_=torch.tensor(seg[1],device=dev)
            return ((cs[:,B_]-cs[:,A_])/(B_-A_).float()[None,:,None]).transpose(0,1).half().cpu().numpy()
        it['T']=int(lp.shape[0])
        r=align(lp,it['ref_st'])
        if r: REF[it['ref_off']:it['ref_off']+len(r[0])]=pool(r); it['ref_seg']=r
        else: stt['echec_ref']+=1
        if a.set=='val':
            r=align(lp,it['top_st'])
            if r: TOP[it['top_off']:it['top_off']+len(r[0])]=pool(r); it['top_seg']=r
            else: stt['echec_top']+=1
        it.pop('path')
        if k%500==0: log('clip',k,'/',len(items),'%.0fs'%(time.time()-t0))
REF.flush()
if TOP is not None: TOP.flush()
stt['controle_argmax']=round(100*stt['controle_argmax']/max(1,stt['controle_clips']),3); stt.update(clips=len(items),syllabes_ref=nref,syllabes_top=ntop,decoupage_different=bad,duree_s=round(time.time()-t0))
pickle.dump(dict(set=a.set,layers=LAYERS,stats=stt,items=items),open(a.out+'_meta.pkl','wb'))
print('FIN_EXTRACT',json.dumps(stt),flush=True)
