#!/usr/bin/env python
# Decodage avec le professeur omniASR LLM regle (best.pt) : LoRA fusionne dans le decodeur.
# --set val : validation (general + JDG) ; --set uncertain : pseudo-etiquetage de Train_uncertain.
import os, sys, csv, json, time, argparse, wave
import torch
S='/workspace/zindi'
NL=chr(10)
ap=argparse.ArgumentParser()
ap.add_argument('--ckpt',default=S+'/runs/teacher/best.pt')
ap.add_argument('--set',default='val')
ap.add_argument('--shard',type=int,default=0); ap.add_argument('--nshards',type=int,default=1)
ap.add_argument('--out',required=True)
ap.add_argument('--bs',type=int,default=16)
ap.add_argument('--limit',type=int,default=0)
A=ap.parse_args()
def log(*a): print(time.strftime('%H:%M:%S'),*a,flush=True)
card_dir=os.path.expanduser('~/.config/fairseq2/assets'); os.makedirs(card_dir,exist_ok=True)
cp=card_dir+'/omni_local.yaml'
if not os.path.exists(cp):
    open(cp,'w').write(NL.join(['name: omniASR_LLM_300M_v2_local','model_family: wav2vec2_llama','model_arch: 300m_v2','checkpoint: file:///workspace/zindi/model/omniASR-LLM-300M-v2.pt','tokenizer_ref: omniASR_tokenizer_written_v2'])+NL)
from fairseq2.models.hub import load_model
from fairseq2.data.tokenizers.hub import load_tokenizer
from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
dev=torch.device('cuda:0')
m=load_model('omniASR_LLM_300M_v2_local',device=dev,dtype=torch.bfloat16)
tok=load_tokenizer('omniASR_tokenizer_written_v2')
ck=torch.load(A.ckpt,map_location='cpu',weights_only=False); st=ck['state']; scale=float(ck.get('scale',1.0))
base={k:v for k,v in st.items() if not k.startswith('lora.')}
miss,unexp=m.load_state_dict(base,strict=False)
assert not unexp, unexp[:5]
loaded=len(base)-len([k for k in base if k in miss])
mods=dict(m.llama_decoder.named_modules()); n=0
with torch.no_grad():
    for k in ck['lora_names']:
        a=st['lora.'+k+'.A'].float().to(dev); b=st['lora.'+k+'.B'].float().to(dev)
        w=mods[k.replace('__','.')].weight
        w.data=(w.data.float()+(b@a)*scale).to(w.dtype); n+=1
m.eval()
log('ckpt pas',ck.get('step'),'| poids encodeur charges',loaded,'/',len(base),'| LoRA fusionnes',n)
pipe=ASRInferencePipeline(None,model=m,tokenizer=tok,device=dev,dtype=torch.bfloat16)
rows=lambda f: list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
if A.set=='val':
    rel=rows('Train_reliable'); bib=rows('Train_religious')
    items=[('general',r) for r in rel if r['recommended_validation']=='1']+[('religieux',r) for r in bib if r['book']=='JDG']
else:
    items=[('uncertain',r) for r in rows('Train_uncertain')]
def dur(r):
    try: return float(r['duration'])
    except Exception:
        with wave.open(S+'/data/'+r['audio_path']) as w: return w.getnframes()/w.getframerate()
items=[(g,r,dur(r)) for g,r in items]
items.sort(key=lambda x:-x[2])
items=items[A.shard::A.nshards]
if A.limit: items=items[len(items)//2:len(items)//2+A.limit]
log('clips',len(items),'audio %.2f h'%(sum(x[2] for x in items)/3600))
out=open(A.out,'w',encoding='utf-8'); t0=time.time(); done=0; aud=0.0
CH=256
for i in range(0,len(items),CH):
    part=items[i:i+CH]
    ok=[x for x in part if 0.3<x[2]<=39.5]
    hyp={}
    if ok:
        hs=pipe.transcribe([S+'/data/'+x[1]['audio_path'] for x in ok],lang=['fon_Latn']*len(ok),batch_size=A.bs)
        for x,h in zip(ok,hs): hyp[x[1]['id']]=h
    for g,r,d in part:
        out.write(json.dumps(dict(id=r['id'],group=g,ref=r.get('transcription') or '',hyp=hyp.get(r['id'],''),dur=d),ensure_ascii=False)+NL)
    out.flush(); done+=len(part); aud+=sum(x[2] for x in part)
    log('fait',done,'/',len(items),'RTF GPU %.4f'%((time.time()-t0)/max(aud,1e-6)))
out.close(); log('FIN')

