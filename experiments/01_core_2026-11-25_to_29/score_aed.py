# Scores Mini-AED en teacher forcing des hypotheses N-best W2V-BERT + KenLM (faisceaux 32 et 64) et de la reference.
# Passe 1 : memoire encodeur W2V-BERT stockee en float16 (controle des logits CTC). Passe 2 : scores avec memoire
# originale (A, B) et permutee (B, derangement fixe), sur la memoire float16 (identique au controle INT8 CPU).
import os, sys, csv, json, time, pickle, argparse, random
import numpy as np, torch, soundfile as sf
S='/workspace/zindi'; sys.path.insert(0,S+'/official'); sys.path.insert(0,S+'/scripts')
from syllabify import tonal_target
from aed_lib import load_dec, seq_scores, to_ids
from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertConfig, SeamlessM4TFeatureExtractor
ap=argparse.ArgumentParser()
ap.add_argument('--nb',required=True); ap.add_argument('--mem',required=True); ap.add_argument('--out',required=True)
ap.add_argument('--ckpt',action='append',default=[]); ap.add_argument('--enc',default=S+'/runs/w2v/best.pt')
ap.add_argument('--seed',type=int,default=20261129); ap.add_argument('--chunk',type=int,default=64)
ap.add_argument('--lpref',default=S+'/lm/val_logprobs_w2v.pkl')
a=ap.parse_args()
dev=torch.device('cuda',0); torch.backends.cuda.matmul.allow_tf32=False
def log(*x): print(time.strftime('%H:%M:%S'),*x,flush=True)
voc=json.load(open(S+'/scripts/vocab_b1.json'))['symbols']; sym2id={s:i for i,s in enumerate(voc)}
NB=pickle.load(open(a.nb,'rb'))['items']; n=len(NB)
PATH={}
for f in ('Train_reliable','Train_religious'):
    for r in csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')): PATH[r['id']]=S+'/data/'+r['audio_path']
src=list(range(n))
if n>1:
    rg=random.Random(a.seed); sh=list(range(n)); rg.shuffle(sh)
    for i in range(n): src[sh[i]]=sh[(i+1)%n]
    assert all(src[i]!=i for i in range(n))
ck=torch.load(a.enc,map_location='cpu',weights_only=False); cfg=Wav2Vec2BertConfig.from_dict(ck['config'])
enc=Wav2Vec2BertForCTC(cfg); enc.load_state_dict(ck['model']); log('encodeur pas',ck.get('step')); del ck
enc.to(dev).eval()
FE=SeamlessM4TFeatureExtractor.from_pretrained(S+'/model/w2v-bert-2.0')
LPREF={x['id']:x['lp'] for x in pickle.load(open(a.lpref,'rb'))['items']}
offs=np.concatenate([[0],np.cumsum([int(x['T']) for x in NB])]).astype(np.int64)
mem=np.lib.format.open_memmap(a.mem,mode='w+',dtype=np.float16,shape=(int(offs[-1]),1024))
chk=dict(clips=0,argmax_accord=0.0,ecart_max=0.0); t0=time.time()
with torch.inference_mode():
    for k,x in enumerate(NB):
        w,sr=sf.read(PATH[x['id']],dtype='float32')
        if w.ndim>1: w=w.mean(1)
        assert sr==16000
        X=FE(w,sampling_rate=16000,padding=False,return_tensors='pt',return_attention_mask=False)['input_features'].to(dev)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            H=enc.wav2vec2_bert(input_features=X).last_hidden_state
            lg=enc.lm_head(H) if k<50 else None
        assert H.shape[1]==int(x['T']),(tuple(H.shape),x['T'])
        if lg is not None:
            lp=torch.log_softmax(lg[0].float(),-1).cpu().numpy(); ref=LPREF[x['id']].astype(np.float32)
            chk['clips']+=1; chk['argmax_accord']+=float((lp.argmax(-1)==ref.argmax(-1)).mean()); chk['ecart_max']=max(chk['ecart_max'],float(np.abs(lp-ref).max()))
        h=H[0].float().cpu().numpy(); assert np.isfinite(h).all() and np.abs(h).max()<6e4
        mem[offs[k]:offs[k+1]]=h.astype(np.float16)
        if k%500==0: log('encodeur',k,'/',n,'%.0fs'%(time.time()-t0))
mem.flush(); chk['argmax_accord']=round(100*chk['argmax_accord']/max(1,chk['clips']),3); chk['ecart_max']=round(chk['ecart_max'],4)
log('controle logits CTC recalcules vs val_logprobs_w2v.pkl',json.dumps(chk))
del enc; torch.cuda.empty_cache()
DECS={}
for s in a.ckpt:
    k,p=s.split('=',1); m,c=load_dec(p); DECS[k]=m.to(dev); log('decodeur',k,'pas',c['step'],'mode',c['mode'])
def memf(i): return torch.from_numpy(np.asarray(mem[offs[i]:offs[i+1]],dtype=np.float32))[None].to(dev)
OUT={}; t1=time.time()
with torch.inference_mode():
    for k,x in enumerate(NB):
        texts=[h['text'] for h in x['hyps'] if h.get('rank32',-1)>=0 or h.get('rank64',-1)>=0]
        seqs=[to_ids(t,sym2id) for t in texts]+[to_ids(tonal_target(x['ref'] or ''),sym2id)]
        rec=dict(texts=texts,n_hyp=len(texts),seqs=seqs,ntok=np.array([len(q)+1 for q in seqs]),scores={})
        Ht=memf(k); Hp=memf(src[k])
        for key,m in DECS.items():
            for tag,H in (('',Ht),('p',Hp)):
                if tag=='p' and not m.cross: continue
                kvs=m.cross_kv(H) if m.cross else None
                sc=[seq_scores(m,kvs,seqs[c:c+a.chunk],None,dev)[0].cpu() for c in range(0,len(seqs),a.chunk)]
                rec['scores'][key[0]+tag+key[1:]]=torch.cat(sc).double().numpy()
        OUT[x['id']]=rec
        if k%500==0: log('decodeurs',k,'/',n,'%.0fs'%(time.time()-t1))
keys=sorted(next(iter(OUT.values()))['scores'])
pickle.dump(dict(order=[x['id'] for x in NB],offs=offs,src=src,check=chk,keys=keys,clips=OUT),open(a.out,'wb'))
print('FIN_SCORE',json.dumps(dict(clips=n,cles=keys,duree_s=round(time.time()-t0),controle=chk)),flush=True)
