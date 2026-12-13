# Controle de l'export INT8 SC-CTC : 60 clips de validation (<= 19 s), glouton FP32 (GPU, sans TF32) contre INT8 (CPU, chargeur d'inference).
# Arret si le score officiel INT8 est plus mauvais que FP32 de plus de 0.01. Comptages seulement.
import os,sys,csv,json,torch
S='/workspace/zindi'; sys.path.insert(0,S+'/scripts'); sys.path.insert(0,S+'/official')
import infer_w2v_sc as W
import scctc
from score import measure
from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertConfig, SeamlessM4TFeatureExtractor
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
ck,sysdir=sys.argv[1],sys.argv[2]
rel=[r for r in csv.DictReader(open(S+'/data/Train_reliable.csv',encoding='utf-8-sig')) if r['recommended_validation']=='1' and float(r['duration'])<=19][:40]
bib=[r for r in csv.DictReader(open(S+'/data/Train_religious.csv',encoding='utf-8-sig')) if r['book']=='JDG' and float(r['duration'])<=19][:20]
rows=rel+bib
fe=SeamlessM4TFeatureExtractor.from_pretrained(sysdir)
voc=json.load(open(sysdir+'/vocab.json',encoding='utf-8'))
def norm(s): return ' '.join(s.split())
waves=[W.read_wav(S+'/data/'+r['audio_path']) for r in rows]
d=torch.load(ck,map_location='cpu',weights_only=False)
m=Wav2Vec2BertForCTC(Wav2Vec2BertConfig.from_dict(d['config'])); scctc.from_config(m); m.load_state_dict(d['model']); del d
m=m.cuda().eval(); H32=[]
with torch.inference_mode():
    for w in waves:
        lg=m(input_features=W.features(fe,w).cuda()).logits[0].float().cpu()
        H32.append(norm(W.greedy(torch.log_softmax(lg,-1),voc)))
del m; torch.cuda.empty_cache()
q=W.load_model(sysdir); torch.set_num_threads(8); H8=[]
with torch.inference_mode():
    for w in waves: H8.append(norm(W.greedy(W.logprobs(q,fe,w),voc)))
refs=[r['transcription'] or '' for r in rows]
s32=float(measure(list(zip(refs,H32)))['score']); s8=float(measure(list(zip(refs,H8)))['score'])
same=sum(a==b for a,b in zip(H32,H8))
print('CONTROLE_INT8 clips',len(rows),'identiques',same,'score_fp32 %.4f score_int8 %.4f'%(s32,s8),flush=True)
sys.exit(0 if s8-s32<=0.01 else 2)
