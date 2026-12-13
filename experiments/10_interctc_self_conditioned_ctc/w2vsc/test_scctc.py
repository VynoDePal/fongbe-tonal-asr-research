# Tests unitaires de scctc.py avant l'entrainement (GPU 0, FP32 sans TF32, puis INT8 sur CPU). Aucun fichier ecrit.
import os,sys,csv,torch,numpy as np,soundfile as sf,torch.nn as nn,torch.nn.functional as F
S='/workspace/zindi'; sys.path.append(S+'/scripts')
import scctc
from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertConfig, SeamlessM4TFeatureExtractor
from torch.ao.nn.quantized.dynamic import Linear as QLinear
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
dev=torch.device('cuda'); B=S+'/model/w2v-bert-2.0'; OK=[True]
def chk(n,c,info=''):
    print(n,'OK' if c else 'ECHEC',info,flush=True); OK[0]=OK[0] and bool(c)
FE=SeamlessM4TFeatureExtractor.from_pretrained(B)
rs=[r for r in csv.DictReader(open(S+'/data/Train_reliable.csv',encoding='utf-8-sig')) if 3.0<float(r['duration'])<6.0][:2]
xs=[]
for r in rs:
    w,_=sf.read(S+'/data/'+r['audio_path'],dtype='float32')
    if w.ndim>1: w=w.mean(1)
    xs.append(torch.from_numpy(np.ascontiguousarray(FE(w,sampling_rate=16000,padding=False,return_tensors='np',return_attention_mask=False)['input_features'][0],dtype=np.float32)))
L=[x.shape[0] for x in xs]; T=max(L)+9
X=torch.zeros(2,T,xs[0].shape[1]); M=torch.zeros(2,T,dtype=torch.long)
for j,x in enumerate(xs): X[j,:L[j]]=x; M[j,:L[j]]=1
X=X.to(dev); M=M.to(dev); print('trames',L,flush=True)
torch.manual_seed(0)
m=Wav2Vec2BertForCTC.from_pretrained(B,vocab_size=36,pad_token_id=0,layerdrop=0.0,add_adapter=False,apply_spec_augment=False,hidden_dropout=0.0,activation_dropout=0.0,attention_dropout=0.0,feat_proj_dropout=0.0,final_dropout=0.0).float().to(dev).eval()
def run(): return m(input_features=X,attention_mask=M).logits
def solo(j): return m(input_features=X[j:j+1,:L[j]]).logits[0]
with torch.no_grad():
    ref=run(); d0=max(float((ref[j,:L[j]]-solo(j)).abs().max()) for j in range(2))
print('ecart lot/seul du modele d origine %.3g'%d0,flush=True)
scctc.install(m,(8,12,16,20),True); enc=m.wav2vec2_bert.encoder
with torch.no_grad(): out=run()
d=float((out-ref).abs().max()); chk('T1_identique_au_depart',d<1e-6,'ecart %.3g'%d)
chk('T2_logits_intermediaires',len(enc.sc_logits)==4 and all(tuple(z.shape)==tuple(out.shape) for z in enc.sc_logits),str(len(enc.sc_logits)))
torch.manual_seed(1); nn.init.normal_(enc.sc_cond.weight,std=0.05); nn.init.normal_(enc.sc_cond.bias,std=0.05)
with torch.no_grad():
    out2=run(); d1=max(float((out2[j,:L[j]]-solo(j)).abs().max()) for j in range(2)); dc=float((out2-out).abs().max())
chk('T3_remplissage_sans_effet',d1<=max(1e-3,3*d0+1e-4),'ecart lot/seul %.3g (origine %.3g)'%(d1,d0))
chk('T3b_reinjection_active',dc>1e-3,'effet %.3g'%dc)
g=torch.Generator().manual_seed(2)
TG=torch.randint(1,36,(2,15),generator=g).to(dev); TL=torch.tensor([15,15],device=dev); FL=M.sum(1)
def ctc(z): return F.ctc_loss(F.log_softmax(z.float(),-1).transpose(0,1),TG.reshape(-1),FL,TL,blank=0,reduction='mean',zero_infinity=True)
def loss_fn():
    lg=run(); return 0.7*ctc(lg)+0.3*sum(ctc(z) for z in enc.sc_logits)/len(enc.sc_logits)
m.train(); nn.init.zeros_(enc.sc_cond.weight); nn.init.zeros_(enc.sc_cond.bias)
m.zero_grad(set_to_none=True); loss_fn().backward()
gc=float(enc.sc_cond.weight.grad.norm()); gh=float(m.lm_head.weight.grad.norm()); ge=float(enc.layers[2].final_layer_norm.weight.grad.norm())
chk('T4_gradients',gc>0 and gh>0 and ge>0,'reinjection %.3g tete %.3g couche3 %.3g'%(gc,gh,ge))
torch.manual_seed(3); nn.init.normal_(enc.sc_cond.weight,std=0.05)
m.zero_grad(set_to_none=True); l1=loss_fn(); l1.backward()
G1={n:p.grad.detach().clone() for n,p in m.named_parameters() if p.grad is not None and ('sc_cond' in n or 'lm_head' in n or ('layers.3.' in n and 'final_layer_norm' in n))}
m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
ck=any(getattr(l,'gradient_checkpointing',False) for l in enc.layers)
m.zero_grad(set_to_none=True); l2=loss_fn(); l2.backward()
dl=abs(float(l1)-float(l2)); dg=max(float((m.get_parameter(n).grad-v).abs().max()/(v.abs().max()+1e-12)) for n,v in G1.items())
chk('T5_checkpointing',ck and dl<1e-4 and dg<1e-3,'actif %s ecart perte %.3g gradient relatif %.3g'%(ck,dl,dg))
m.zero_grad(set_to_none=True); m.gradient_checkpointing_disable(); m.eval()
sd={k:v.detach().cpu() for k,v in m.state_dict().items()}; cfg=m.config.to_dict()
chk('T6a_cles',any('sc_cond' in k for k in sd) and sum('lm_head' in k for k in sd)==2 and cfg.get('sc_taps')==[8,12,16,20],str(cfg.get('sc_taps')))
with torch.no_grad(): o1=run()
m2=Wav2Vec2BertForCTC(Wav2Vec2BertConfig.from_dict(cfg)); scctc.from_config(m2); m2.load_state_dict(sd); m2=m2.to(dev).eval()
with torch.no_grad(): o2=m2(input_features=X,attention_mask=M).logits
chk('T6_rechargement',float((o1-o2).abs().max())<1e-5,'ecart %.3g'%float((o1-o2).abs().max()))
del m2,m; torch.cuda.empty_cache()
m3=Wav2Vec2BertForCTC(Wav2Vec2BertConfig.from_dict(cfg)); scctc.from_config(m3); m3.load_state_dict(sd); m3.eval()
x=X[0:1,:L[0]].cpu(); torch.set_num_threads(4)
with torch.no_grad(): f32=m3(input_features=x).logits
q=torch.ao.quantization.quantize_dynamic(m3,{nn.Linear},dtype=torch.qint8,inplace=True); e=q.wav2vec2_bert.encoder
with torch.no_grad(): i8=q(input_features=x).logits
agree=float((f32.argmax(-1)==i8.argmax(-1)).float().mean())
chk('T7_int8',bool(torch.isfinite(i8).all()) and isinstance(e._sc_root[0].lm_head,QLinear) and isinstance(e.sc_cond,QLinear) and len(e.sc_logits)==4,'accord argmax FP32/INT8 %.3f (tete aleatoire)'%agree)
print('TESTS_OK' if OK[0] else 'TESTS_ECHEC',flush=True)
sys.exit(0 if OK[0] else 1)
