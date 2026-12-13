# Audit FonW2V : comportement SSL du checkpoint sur 64 vrais clips (Train_reliable, lecture seule), sans mise a jour des poids.
import csv,random,wave,torch,numpy as np
from fairseq2.models.wav2vec2 import Wav2Vec2Config
from fairseq2.models.wav2vec2.factory import create_wav2vec2_model
from fairseq2.models.transformer import TransformerNormOrder
from fairseq2.nn import BatchLayout
c=Wav2Vec2Config(); e=c.encoder_config
e.model_dim=1024; e.num_encoder_layers=24; e.num_encoder_attn_heads=16; e.ffn_inner_dim=4096; e.dropout_p=0.0
c.quantized_dim=768; c.final_dim=768; e.layer_norm_features=False; e.feature_extractor_bias=True; e.feature_extractor_layer_norm_convs=True; e.layer_drop_p=0.0; e.norm_order=TransformerNormOrder.PRE; c.codebook_sampling_temperature=(2.0,0.1,0.999995)
m=create_wav2vec2_model(c); m.load_state_dict(torch.load('/workspace/fonw2v_audit/ckpt/omniASR-W2V-300M.pt',map_location='cpu',weights_only=True)['model'],strict=True)
dev=torch.device('cuda:0'); m=m.to(dev)
R=[r for r in csv.DictReader(open('/workspace/zindi/data/Train_reliable.csv',encoding='utf-8')) if 4<=float(r['duration'])<=12]
random.Random(42).shuffle(R); R=R[:64]
def load(p):
    with wave.open('/workspace/zindi/data/'+p) as w: a=np.frombuffer(w.readframes(w.getnframes()),dtype=np.int16).astype(np.float32)/32768
    return a
for norm in (False,True):
  for mode in ('train','eval'):
    m.train(mode=='train'); torch.manual_seed(42); hist=torch.zeros(2,320,device=dev); acc=[];ctr=[];div=[];pen=[];cp=[];pp=[];tmp=[]
    for i in range(0,64,8):
        A=[load(r['audio_path']) for r in R[i:i+8]]
        if norm: A=[(a-a.mean())/(a.std()+1e-5) for a in A]
        L=[len(a) for a in A]; x=torch.zeros(len(A),max(L),device=dev)
        for j,a in enumerate(A): x[j,:len(a)]=torch.from_numpy(a)
        lay=BatchLayout(tuple(x.shape),L,device=dev)
        with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
            loss,out=m(x,lay)
        n=out.num_targets; lg=out.logits.float()
        acc.append(float((lg.argmax(-1)==0).float().mean())); ctr.append(float(loss.contrastive)/n); div.append(float(loss.diversity)/n); pen.append(float(loss.features_penalty)/n)
        q=out.quantizer_output; cp.append(float(q.code_perplexity)); pp.append(float(q.prob_perplexity)); tmp.append(q.temperature)
        with torch.no_grad():
            f=m.run_frontend(x,lay) if False else None
    print('REEL norm=%s mode=%s contrastive=%.3f acc_contrastive=%.3f diversity=%.4f prob_ppl=%.1f code_ppl=%.1f /640 penalty=%.4f temp=%.3f'%(norm,mode,np.mean(ctr),np.mean(acc),np.mean(div),np.mean(pp),np.mean(cp),np.mean(pen),tmp[-1]),flush=True)
