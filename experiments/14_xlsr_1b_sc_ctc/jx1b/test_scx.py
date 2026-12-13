# Tests de scx.py sur XLS-R 1B (GPU 0) : identite au depart, nombre et forme des brouillons, effet de la reinjection,
# gradients presents et finis, rechargement depuis la config, invariance au remplissage (information).
import sys,csv,json,torch,numpy as np,soundfile as sf,torch.nn.functional as F
S='/workspace/zindi'; sys.path.insert(0,S+'/scripts')
import scx
from transformers import Wav2Vec2ForCTC, Wav2Vec2Config
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
NS=len(json.load(open(sys.argv[1],encoding='utf-8'))['symbols'])
torch.manual_seed(0)
m=Wav2Vec2ForCTC.from_pretrained(S+'/model/xls-r-1b',vocab_size=36,pad_token_id=0,layerdrop=0.0,final_dropout=0.0,mask_time_prob=0.25,mask_time_length=10,mask_time_min_masks=2).float().cuda().eval()
c=m.config; print('config couches',c.num_hidden_layers,'dim',c.hidden_size,'stable',c.do_stable_layer_norm,'norme',c.feat_extract_norm,'params %.1fM'%(sum(p.numel() for p in m.parameters())/1e6),flush=True)
R=[r for r in csv.DictReader(open(S+'/data/Train_reliable.csv',encoding='utf-8-sig')) if r['recommended_validation']!='1'][:2]
def wv(r,n):
    w,sr=sf.read(S+'/data/'+r['audio_path'],dtype='float32')
    if w.ndim>1: w=w.mean(1)
    w=w[:n]; w=(w-w.mean())/np.sqrt(w.var()+1e-7); return torch.from_numpy(np.ascontiguousarray(w,dtype=np.float32))
A=wv(R[0],64000); B=wv(R[1],40000)
X=torch.zeros(2,len(A)); M=torch.zeros(2,len(A),dtype=torch.long); X[0]=A; M[0]=1; X[1,:len(B)]=B; M[1,:len(B)]=1
X=X.cuda(); M=M.cuda()
with torch.no_grad(): ref=m(input_values=X,attention_mask=M).logits
scx.install(m,[16,32],[8,24,40],NS)
E=m.wav2vec2.encoder
with torch.no_grad(): out=m(input_values=X,attention_mask=M).logits
d=float((out-ref).abs().max()); print('T1 identite au depart ecart %.2e'%d,flush=True); assert d<1e-4
ok=len(E.sc_logits)==2 and len(E.sc_syl_logits)==3 and all(z.shape==out.shape for z in E.sc_logits) and all(z.shape[:2]==out.shape[:2] and z.shape[2]==NS for z in E.sc_syl_logits)
print('T2 brouillons',len(E.sc_logits),len(E.sc_syl_logits),tuple(out.shape),NS,ok,flush=True); assert ok
fl=m._get_feat_extract_output_lengths(M.sum(1))
with torch.no_grad(): solo=m(input_values=B[None].cuda()).logits
n1=int(fl[1]); print('T3 invariance au remplissage (information) ecart %.2e'%float((solo[0,:n1]-out[1,:n1]).abs().max()),flush=True)
with torch.no_grad():
    E.sc_cond.weight.normal_(0,0.05); E.sc_syl_cond.weight.normal_(0,0.05)
    o2=m(input_values=X,attention_mask=M).logits
d4=float((o2-out).abs().max()); print('T4 reinjection active ecart %.2e'%d4,flush=True); assert d4>1e-3
with torch.no_grad(): E.sc_cond.weight.zero_(); E.sc_syl_cond.weight.zero_()
m.train(); m.freeze_feature_encoder(); m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
with torch.autocast('cuda',dtype=torch.bfloat16): lg=m(input_values=X,attention_mask=M).logits
fl=fl.clamp(max=lg.shape[1])
T=torch.randint(1,36,(2,10),device='cuda'); TS=torch.randint(2,NS,(2,5),device='cuda')
def ctc(z,t,n): return F.ctc_loss(F.log_softmax(z.float(),-1).transpose(0,1),t,fl,torch.full((2,),n,device='cuda'),blank=0,zero_infinity=True)
loss=0.7*ctc(lg,T,10)+0.3*sum(ctc(z,T,10) for z in E.sc_logits)/2+0.15*sum(ctc(z,TS,5) for z in E.sc_syl_logits)/3
loss.backward()
P={'sc_cond':E.sc_cond.weight,'syl_head':E.sc_syl_head.weight,'syl_cond':E.sc_syl_cond.weight,'lm_head':m.lm_head.weight,'couche0_q':E.layers[0].attention.q_proj.weight,'couche47_fc2':E.layers[47].feed_forward.output_dense.weight}
G={k:(None if v.grad is None else float(v.grad.norm())) for k,v in P.items()}
print('T5 gradients',json.dumps(G),'perte %.3f'%float(loss),flush=True); assert all(g is not None and np.isfinite(g) and g>0 for g in G.values())
m.zero_grad(set_to_none=True); m.eval()
with torch.no_grad():
    E.sc_cond.weight.normal_(0,0.05); o5=m(input_values=X,attention_mask=M).logits
    m2=Wav2Vec2ForCTC(Wav2Vec2Config.from_dict(m.config.to_dict())); scx.from_config(m2); m2.load_state_dict(m.state_dict()); m2=m2.cuda().eval()
    o6=m2(input_values=X,attention_mask=M).logits
d6=float((o6-o5).abs().max()); print('T6 rechargement depuis la config ecart %.2e'%d6,flush=True); assert d6<1e-4
print('TESTS_OK',flush=True)
