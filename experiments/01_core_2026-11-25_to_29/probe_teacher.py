import os, sys, csv, time, json, random, unicodedata
import torch
S='/workspace/zindi'
card_dir=os.path.expanduser('~/.config/fairseq2/assets'); os.makedirs(card_dir,exist_ok=True)
open(card_dir+'/omni_local.yaml','w').write('name: omniASR_LLM_300M_v2_local\nmodel_family: wav2vec2_llama\nmodel_arch: 300m_v2\ncheckpoint: file:///workspace/zindi/model/omniASR-LLM-300M-v2.pt\ntokenizer_ref: omniASR_tokenizer_written_v2\n')
from fairseq2.models.hub import load_model
from fairseq2.data.tokenizers.hub import load_tokenizer
dev=torch.device('cuda:0')
t0=time.time()
try:
    m=load_model('omniASR_LLM_300M_v2_local',device=dev,dtype=torch.bfloat16); card='local'
except Exception as e:
    print('carte locale KO:',repr(e)[:300],flush=True)
    m=load_model('omniASR_LLM_300M_v2',device=dev,dtype=torch.bfloat16); card='hub'
tok=load_tokenizer('omniASR_tokenizer_written_v2')
print('chargement',card,round(time.time()-t0,1),'s, memoire GPU %.2f Go'%(torch.cuda.memory_allocated(0)/1e9),flush=True)
n=lambda mod: sum(p.numel() for p in mod.parameters())
print('params total %.0fM'%(n(m)/1e6),{k:round(n(v)/1e6) for k,v in m.named_children()},flush=True)
vi=tok.vocab_info; print("vocab",vi.size,"unk",vi.unk_idx,"bos",vi.bos_idx,"eos",vi.eos_idx,"pad",vi.pad_idx,flush=True)
enc=tok.create_encoder(); dec=tok.create_decoder(skip_special_tokens=True)
rows=lambda f: list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
rel=rows('Train_reliable'); bib=rows('Train_religious')
val=[('general',r) for r in rel if r['recommended_validation']=='1']+[('religieux',r) for r in bib if r['book']=='JDG']
txt=[unicodedata.normalize('NFC',r['transcription'] or '') for r in rel[:3000]]
bad=0; unk=0; ex=[]
for t in txt:
    ids=enc(t); back=dec(ids)
    if vi.unk_idx is not None: unk+=int((ids==vi.unk_idx).sum())
    if ' '.join(unicodedata.normalize('NFC',str(back)).split())!=' '.join(t.split()):
        bad+=1
        if len(ex)<3: ex.append((t[:80],str(back)[:80]))
print('tokenizer: lignes non restituees',bad,'/',len(txt),'tokens inconnus',unk,flush=True)
for e in ex: print("  ref:",e[0],"| retour:",e[1])
print('tokens par ligne', round(sum(len(enc(t)) for t in txt[:500])/500,1))
from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
pipe=ASRInferencePipeline(None,model=m,tokenizer=tok,device=dev,dtype=torch.bfloat16)
rg=random.Random(0)
sub=rg.sample([x for x in val if x[0]=='general'],80)+rg.sample([x for x in val if x[0]=='religieux'],40)
paths=[S+'/data/'+r['audio_path'] for _,r in sub]
t0=time.time()
for lang in ('fon_Latn',None):
    try:
        hyp=pipe.transcribe(paths,lang=[lang]*len(paths) if lang else None,batch_size=8)
    except Exception as e:
        print('transcribe',lang,'KO',repr(e)[:300],flush=True); continue
    sys.path.insert(0,S+'/official'); from score import measure
    for g in ('general','religieux'):
        pairs=[(r['transcription'],h) for (gg,r),h in zip(sub,hyp) if gg==g]
        print('zero-shot',lang,g,{k:round(v,4) for k,v in measure(pairs).items() if isinstance(v,float)},flush=True)
    print('  exemple:',hyp[0][:100],'| ref:',sub[0][1]['transcription'][:100],flush=True)
print('inference',round(time.time()-t0,1),'s, pic GPU %.2f Go'%(torch.cuda.max_memory_allocated(0)/1e9))
print('FIN')
