# Controle : attention rapide == attention d origine (FP32), puis accord INT8 / FP32 et vitesse sur 1 thread.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import sys, csv, time, gc, torch
torch.set_num_threads(1)
sys.path.insert(0,'/workspace/zindi/scripts')
import infer_w2v as I
from transformers import Wav2Vec2BertConfig, Wav2Vec2BertForCTC, SeamlessM4TFeatureExtractor
from transformers.models.wav2vec2_bert import modeling_wav2vec2_bert as MW
S='/workspace/zindi'
rows=list(csv.DictReader(open(S+'/val_check.csv',encoding='utf-8-sig')))[:4]
fe=SeamlessM4TFeatureExtractor.from_pretrained(S+'/system_w2v')
ck=torch.load(S+'/runs/w2v/best.pt',map_location='cpu',weights_only=False)
fp=Wav2Vec2BertForCTC(Wav2Vec2BertConfig.from_dict(ck['config'])); fp.load_state_dict(ck['model']); fp.eval(); voc=ck['vocab']; del ck
orig=MW.Wav2Vec2BertSelfAttention.forward
ref={}; worst=0.0
with torch.inference_mode():
    for r in rows:
        w=I.read_wav(S+'/data/'+r['audio_path']); x=I.features(fe,w)
        MW.Wav2Vec2BertSelfAttention.forward=orig; a=fp(input_features=x).logits[0].float()
        MW.Wav2Vec2BertSelfAttention.forward=I.fast_attn_forward; b=fp(input_features=x).logits[0].float()
        d=float((a-b).abs().max()); worst=max(worst,d); ref[r['id']]=(w,x,a)
        print('attention',r['id'],'trames',a.shape[0],'ecart max %.2e'%d,'argmax identique %.4f'%float((a.argmax(-1)==b.argmax(-1)).float().mean()),flush=True)
del fp; gc.collect()
assert worst<1e-2, worst
qm=I.load_model(S+'/system_w2v')
tt=0.0; ta=0.0; agree=0; tot=0
with torch.inference_mode():
    for r in rows:
        w,x,a=ref[r['id']]
        t0=time.time(); c=qm(input_features=x).logits[0].float(); dt=time.time()-t0
        tt+=dt; ta+=len(w)/16000; agree+=int((a.argmax(-1)==c.argmax(-1)).sum()); tot+=a.shape[0]
        print('int8',r['id'],'%.2fs pour %.2fs audio'%(dt,len(w)/16000),flush=True)
        print('   fp  :',I.greedy(a,voc)[:90]); print('   int8:',I.greedy(c,voc)[:90])
print('accord argmax INT8/FP32 %.4f'%(agree/tot),'| RTF encodeur 1 thread %.3f'%(tt/ta))
print('CHECK_OK')
