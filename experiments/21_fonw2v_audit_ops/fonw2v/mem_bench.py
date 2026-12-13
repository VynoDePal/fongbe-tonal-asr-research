# Audit FonW2V : chargement strict + mesure memoire forward/backward (aucun optimizer.step, aucun entrainement), audio synthetique.
import time,torch,sys
from fairseq2.models.wav2vec2 import Wav2Vec2Config
from fairseq2.models.wav2vec2.factory import create_wav2vec2_model
from fairseq2.models.wav2vec2.ac import apply_ac_to_wav2vec2
from fairseq2.models.transformer import TransformerNormOrder
from fairseq2.nn import BatchLayout
c=Wav2Vec2Config(); e=c.encoder_config
e.model_dim=1024; e.num_encoder_layers=24; e.num_encoder_attn_heads=16; e.ffn_inner_dim=4096; e.dropout_p=0.0
c.quantized_dim=768; c.final_dim=768; e.layer_norm_features=False; e.feature_extractor_bias=True; e.feature_extractor_layer_norm_convs=True; e.layer_drop_p=0.0; e.norm_order=TransformerNormOrder.PRE; c.codebook_sampling_temperature=(2.0,0.1,0.999995)
sd=torch.load('/workspace/fonw2v_audit/ckpt/omniASR-W2V-300M.pt',map_location='cpu',weights_only=True)['model']
m=create_wav2vec2_model(c)
r=m.load_state_dict(sd,strict=True); print('STRICT_OK',r)
print('num_updates_apres_chargement',int(m.quantizer.num_updates))
AC=sys.argv[1]=='ac'
if AC: apply_ac_to_wav2vec2(m,1)
dev=torch.device('cuda:0'); m=m.to(dev).train()
torch.manual_seed(42)
for n,sec in ((1,15),(2,15),(4,15),(6,15),(8,15),(12,15)):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
    try:
        x=torch.randn(n,int(sec*16000),device=dev); x=(x-x.mean(-1,keepdim=True))/x.std(-1,keepdim=True)
        lay=BatchLayout(tuple(x.shape),[x.shape[1]]*n,device=dev)
        ts=[]
        for it in range(3):
            torch.cuda.synchronize(); t=time.time()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss,out=m(x,lay)
            tot=loss.aggregate/out.num_targets
            tot.backward(); m.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); ts.append(time.time()-t)
        print('MESURE ac=%s lot=%dx%ds audio=%ds pic_alloue=%.2fGo pic_reserve=%.2fGo temps=%.2fs debit=%.0fs_audio/s contrastive=%.3f diversity=%.3f penalty=%.4f cibles=%d'%(AC,n,sec,n*sec,torch.cuda.max_memory_allocated(dev)/1e9,torch.cuda.max_memory_reserved(dev)/1e9,min(ts[1:]),n*sec/min(ts[1:]),float(loss.contrastive/out.num_targets),float(loss.diversity/out.num_targets),float(loss.features_penalty/out.num_targets),out.num_targets),flush=True)
        del loss,out,tot,x
    except torch.OutOfMemoryError:
        print('OOM ac=%s lot=%dx%ds'%(AC,n,sec),flush=True); break
print('num_updates_fin',int(m.quantizer.num_updates))
