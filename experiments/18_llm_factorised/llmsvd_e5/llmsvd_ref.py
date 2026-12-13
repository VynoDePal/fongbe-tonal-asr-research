# Perte de reference d'omniASR LLM 300M v2 d'origine (fairseq2, FP32, mode eval) sur 16 clips de validation generale (<= 20 s),
# pour verifier la reimplementation PyTorch. Ecrit aussi les indices speciaux (BOS, EOS, marqueur de langue, langue fon).
import os,sys,csv,json,random,wave,time,argparse
import numpy as np,torch,torch.nn.functional as F
S='/workspace/zindi'; NL=chr(10)
sys.path.insert(0,S+'/official')
from syllabify import tonal_target
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); ap.add_argument('--n',type=int,default=16); a=ap.parse_args()
def log(*x): print(time.strftime('%H:%M:%S'),*x,flush=True)
card_dir=os.path.expanduser('~/.config/fairseq2/assets'); os.makedirs(card_dir,exist_ok=True); cp=card_dir+'/omni_local.yaml'
if not os.path.exists(cp):
    open(cp,'w').write(NL.join(['name: omniASR_LLM_300M_v2_local','model_family: wav2vec2_llama','model_arch: 300m_v2','checkpoint: file:///workspace/zindi/model/omniASR-LLM-300M-v2.pt','tokenizer_ref: omniASR_tokenizer_written_v2'])+NL)
from fairseq2.models.hub import load_model
from fairseq2.data.tokenizers.hub import load_tokenizer
try:
    from fairseq2.datasets import Seq2SeqBatch
except ImportError:
    from fairseq2.datasets.batch import Seq2SeqBatch
dev=torch.device('cuda:0')
tok=load_tokenizer('omniASR_tokenizer_written_v2'); VI=tok.vocab_info; enc=tok.create_encoder()
PAD,BOS,EOS,UNK=VI.pad_idx,VI.bos_idx,VI.eos_idx,VI.unk_idx
def encode(t):
    ids=enc(t).tolist()
    while ids and ids[0]==BOS: ids=ids[1:]
    while ids and ids[-1]==EOS: ids=ids[:-1]
    return ids
def read(p):
    with wave.open(S+'/data/'+p,'rb') as w:
        sr=w.getframerate(); ch=w.getnchannels(); x=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32)/32768.0
    assert sr==16000, sr
    if ch>1: x=x.reshape(-1,ch).mean(1)
    x=torch.from_numpy(x.copy()); return F.layer_norm(x,x.shape)
rel=list(csv.DictReader(open(S+'/data/Train_reliable.csv',encoding='utf-8-sig')))
VA=[r for r in rel if r['recommended_validation']=='1' and float(r['duration'])<=20 and ' '.join(tonal_target(r['transcription'] or '').split())]
SEL=random.Random(0).sample(VA,a.n)
m=load_model('omniASR_LLM_300M_v2_local',device=dev,dtype=torch.float32); m.eval()
lm=getattr(m,'lang_mapping',None) or {}
fon=lm.get('fon_latn',lm.get('fon_Latn'))
st=getattr(m,'special_tokens',None)
info=dict(bos=int(BOS),eos=int(EOS),pad=int(PAD),unk=int(UNK),lid_marker=(int(st.lid_marker) if st is not None else None),fon_idx=(int(fon) if fon is not None else None),
          lang_p=float(getattr(m,'lang_embeddings_p',0.0)),stacking=int(getattr(m,'encoder_stacking',1)),model_type=str(getattr(m,'model_type','')),text_frontend=list(m.text_frontend.weight.shape))
log('INFO',json.dumps(info))
items=[]
with torch.no_grad():
    for r in SEL:
        t=' '.join(tonal_target(r['transcription'] or '').split()); ids=encode(t); w=read(r['audio_path'])
        b=Seq2SeqBatch(source_seqs=w[None].to(dev),source_seq_lens=[int(w.shape[0])],target_seqs=torch.tensor([ids],device=dev),target_seq_lens=[len(ids)],example={'lang':['fon_Latn']})
        l=float(m(b)); items.append(dict(id=r['id'],path=r['audio_path'],text=r['transcription'],ids=ids,loss=l,dur=float(r['duration'])))
        log('REF',r['id'],len(ids),'%.4f'%l)
json.dump(dict(info,items=items),open(a.out,'w'),ensure_ascii=False)
log('FIN')
