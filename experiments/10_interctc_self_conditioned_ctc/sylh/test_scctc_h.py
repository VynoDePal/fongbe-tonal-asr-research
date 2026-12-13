# Tests unitaires de scctc_h.py sur w2vsc2 (GPU 0, FP32 sans TF32 ; INT8 sur CPU). Aucun fichier ecrit. argv[1] = vocabulaire syllabes.
import sys,csv,json,torch,numpy as np,soundfile as sf,torch.nn as nn,torch.nn.functional as F
S='/workspace/zindi'; sys.path.append(S+'/scripts')
import scctc,scctc_h
from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertConfig, SeamlessM4TFeatureExtractor
from torch.ao.nn.quantized.dynamic import Linear as QLinear
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
dev=torch.device('cuda'); OK=[True]
def chk(n,c,info=''):
    print(n,'OK' if c else 'ECHEC',info,flush=True); OK[0]=OK[0] and bool(c)
NS=len(json.load(open(sys.argv[1],encoding='utf-8'))['symbols'])
FE=SeamlessM4TFeatureExtractor.from_pretrained(S+'/model/w2v-bert-2.0')
rs=[r for r in csv.DictReader(open(S+'/data/Train_reliable.csv',encoding='utf-8-sig')) if 3.0<float(r['duration'])<6.0][:2]
xs=[]
for r in rs:
    w,_=sf.read(S+'/data/'+r['audio_path'],dtype='float32')
    if w.ndim>1: w=w.mean(1)
    xs.append(torch.from_numpy(np.ascontiguousarray(FE(w,sampling_rate=16000,padding=False,return_tensors='np',return_attention_mask=False)['input_features'][0],dtype=np.float32)))
L=[x.shape[0] for x in xs]; T=max(L)+9
X=torch.zeros(2,T,xs[0].shape[1]); M=torch.zeros(2,T,dtype=torch.long)
for j,x in enumerate(xs): X[j,:L[j]]=x; M[j,:L[j]]=1
X=X.to(dev); M=M.to(dev)
ck=torch.load(S+'/runs/w2vsc2/best.pt',map_location='cpu',weights_only=False); SD=ck['model']; CF=ck['config']; del ck
a=Wav2Vec2BertForCTC(Wav2Vec2BertConfig.from_dict(CF)); scctc.from_config(a); a.load_state_dict(SD); a=a.to(dev).eval()
with torch.no_grad():
    ra=a(input_features=X,attention_mask=M).logits; ia=[z.clone() for z in a.wav2vec2_bert.encoder.sc_logits]
    d0=max(float((ra[j,:L[j]]-a(input_features=X[j:j+1,:L[j]]).logits[0]).abs().max()) for j in range(2))
print('ecart lot/seul w2vsc2 %.3g'%d0,flush=True)
del a; torch.cuda.empty_cache()
b=Wav2Vec2BertForCTC(Wav2Vec2BertConfig.from_dict(CF)); scctc_h.install(b,CF['sc_taps'],[8,16],NS)
mk=b.load_state_dict(SD,strict=False)
chk('T0_cles_nouvelles',not mk.unexpected_keys and len(mk.missing_keys)==4 and all('sc_syl' in k for k in mk.missing_keys),str(mk.missing_keys))
b=b.to(dev).eval(); enc=b.wav2vec2_bert.encoder
def run(): return b(input_features=X,attention_mask=M).logits
with torch.no_grad(): rb=run()
d=float((rb-ra).abs().max()); di=max(float((u-v).abs().max()) for u,v in zip(enc.sc_logits,ia))
chk('T1_identique_w2vsc2',d<1e-5 and di<1e-5,'ecart final %.3g intermediaires %.3g'%(d,di))
chk('T2_logits_syllabes',len(enc.sc_syl_logits)==2 and all(tuple(z.shape)==(2,rb.shape[1],NS) for z in enc.sc_syl_logits),str([tuple(z.shape) for z in enc.sc_syl_logits]))
torch.manual_seed(1); nn.init.normal_(enc.sc_syl_cond.weight,std=0.05); nn.init.normal_(enc.sc_syl_cond.bias,std=0.05)
with torch.no_grad():
    o2=run(); d1=max(float((o2[j,:L[j]]-b(input_features=X[j:j+1,:L[j]]).logits[0]).abs().max()) for j in range(2)); dc=float((o2-rb).abs().max())
chk('T3_remplissage_sans_effet',d1<=max(1e-3,3*d0+1e-4),'ecart lot/seul %.3g'%d1)
chk('T3b_reinjection_syllabes_active',dc>1e-3,'effet %.3g'%dc)
nn.init.zeros_(enc.sc_syl_cond.weight); nn.init.zeros_(enc.sc_syl_cond.bias)
b.train(); g=torch.Generator().manual_seed(2)
TG=torch.randint(2,36,(30,),generator=g).to(dev); TL=torch.tensor([15,15],device=dev)
SG=torch.randint(2,NS,(16,),generator=g).to(dev); SL=torch.tensor([8,8],device=dev); FL=M.sum(1)
def ctc(z,t,tl): return F.ctc_loss(F.log_softmax(z.float(),-1).transpose(0,1),t,FL,tl,blank=0,reduction='mean',zero_infinity=True)
lg=run()
loss=0.7*ctc(lg,TG,TL)+0.3*sum(ctc(z,TG,TL) for z in enc.sc_logits)/len(enc.sc_logits)+0.15*sum(ctc(z,SG,SL) for z in enc.sc_syl_logits)/len(enc.sc_syl_logits)
b.zero_grad(set_to_none=True); loss.backward()
gh=float(enc.sc_syl_head.weight.grad.norm()); gc=float(enc.sc_syl_cond.weight.grad.norm()); ge=float(enc.layers[2].final_layer_norm.weight.grad.norm())
chk('T4_gradients',gh>0 and gc>0 and ge>0,'tete syl %.3g reinjection syl %.3g couche3 %.3g'%(gh,gc,ge))
b.zero_grad(set_to_none=True); b.eval()
sd={k:v.detach().cpu() for k,v in b.state_dict().items()}; cfg=b.config.to_dict()
chk('T5a_config',cfg.get('sc_syl_taps')==[8,16] and cfg.get('sc_syl_n')==NS and cfg.get('sc_taps')==CF['sc_taps'],str(cfg.get('sc_syl_taps')))
with torch.no_grad(): o1=run()
m2=Wav2Vec2BertForCTC(Wav2Vec2BertConfig.from_dict(cfg)); scctc_h.from_config(m2); m2.load_state_dict(sd); m2=m2.to(dev).eval()
with torch.no_grad(): o3=m2(input_features=X,attention_mask=M).logits
chk('T5_rechargement',float((o1-o3).abs().max())<1e-5,'ecart %.3g'%float((o1-o3).abs().max()))
del m2,b; torch.cuda.empty_cache()
m3=Wav2Vec2BertForCTC(Wav2Vec2BertConfig.from_dict(cfg)); scctc_h.from_config(m3); m3.load_state_dict(sd); m3.eval()
x=X[0:1,:L[0]].cpu(); torch.set_num_threads(4)
q=torch.ao.quantization.quantize_dynamic(m3,{nn.Linear},dtype=torch.qint8,inplace=True); e=q.wav2vec2_bert.encoder
with torch.no_grad(): i8=q(input_features=x).logits
chk('T6_int8',bool(torch.isfinite(i8).all()) and isinstance(e.sc_syl_head,QLinear) and isinstance(e.sc_syl_cond,QLinear) and len(e.sc_syl_logits)==2)
print('TESTS_OK' if OK[0] else 'TESTS_ECHEC',flush=True)
sys.exit(0 if OK[0] else 1)
