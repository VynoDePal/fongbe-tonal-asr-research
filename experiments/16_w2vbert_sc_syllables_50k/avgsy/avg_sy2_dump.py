# Moyenne de poids a3h + w2vsy2 calculee en memoire (aucun checkpoint ecrit par defaut), puis log-probabilites de validation
# au format val_logprobs.pkl (meme boucle que dump_val_logprobs_sch.py). Sources en lecture seule.
# Usage : avg_sy2_dump.py POIDS_A3H CONFIG sortie.pkl [checkpoint_a_ecrire]
# CONFIG a3h : configuration de a3h (caracteres 8/12/16/20), cles sc_syl de w2vsy2 retirees.
# CONFIG sy2 : configuration de w2vsy2 (caracteres 8/16 + syllabes 4/12/20), tete syllabes de w2vsy2 conservee telle quelle.
import sys,os,csv,pickle,torch,numpy as np,soundfile as sf,torch.nn.functional as F
S='/workspace/zindi'; sys.path.append(S+'/scripts')
import scctc
import scctc_h
from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertConfig, SeamlessM4TFeatureExtractor
wa=float(sys.argv[1]); mode=sys.argv[2]; OUT=sys.argv[3]; SAVE=sys.argv[4] if len(sys.argv)>4 else ''
assert 0<wa<1 and mode in ('a3h','sy2')
for p in (OUT,SAVE):
    if p: assert not os.path.exists(p) and not os.path.exists(p+'.tmp'),'existe '+p
A=torch.load(S+'/runs/avgsc3h/best.pt',map_location='cpu',weights_only=False)
B=torch.load(S+'/runs/w2vsy2/best.pt',map_location='cpu',weights_only=False)
assert A['vocab']==B['vocab'],'vocab'
KA=set(A['model']); KB=set(B['model'])
assert KA<=KB and all('sc_syl' in k for k in KB-KA),'cles'
sd={}
for k in KA:
    a=A['model'][k]; b=B['model'][k]; assert a.shape==b.shape,k
    sd[k]=(wa*a.double()+(1-wa)*b.double()).to(a.dtype) if a.is_floating_point() else a.clone()
if mode=='sy2':
    for k in KB-KA: sd[k]=B['model'][k].clone()
    cfgd=B['config']
else:
    cfgd=A['config']
voc=A['vocab']; kind=A.get('kind'); del A,B
cfg=Wav2Vec2BertConfig.from_dict(cfgd); m=Wav2Vec2BertForCTC(cfg); scctc_h.from_config(m); assert getattr(cfg,'sc_taps',None)
m.load_state_dict(sd,strict=True)
print('moyenne poids_a3h',wa,'config',mode,'cles',len(sd),'sc_taps',cfg.sc_taps,'syl',getattr(cfg,'sc_syl_taps',None),flush=True)
if SAVE:
    os.makedirs(os.path.dirname(SAVE),exist_ok=True)
    torch.save({'model':sd,'vocab':voc,'config':cfgd,'kind':kind,'step':None,'avg':dict(poids={'a3h':wa,'w2vsy2':1-wa},config=mode)},SAVE+'.tmp')
    os.replace(SAVE+'.tmp',SAVE); print('ecrit',SAVE,flush=True)
del sd
m=m.cuda().eval()
FE=SeamlessM4TFeatureExtractor.from_pretrained(S+'/model/w2v-bert-2.0')
rows=lambda f: list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
items=[('general',r) for r in rows('Train_reliable') if r['recommended_validation']=='1']+[('religieux',r) for r in rows('Train_religious') if r['book']=='JDG']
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
        if j%500==0: print('fait',j,len(items),flush=True)
pickle.dump({'vocab':voc,'items':out},open(OUT+'.tmp','wb')); os.replace(OUT+'.tmp',OUT)
print('FIN',len(out))
