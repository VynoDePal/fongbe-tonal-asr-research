# Execute les exemples des fiches B et C sur les dossiers prepares (au lieu de snapshot_download).
import json, sys, unicodedata, torch, soundfile as sf
from safetensors.torch import load_file
torch.set_num_threads(8)
WAV='/path/to/audio.wav'
def greedy(ids,vocab):
    chars,prev=[],-1
    for i in ids:
        if i!=prev and i!=0: chars.append(vocab[i])
        prev=i
    return unicodedata.normalize('NFC',' '.join(''.join(chars).split()))
d='/workspace/hfpub/fongbe-w2v-bert-2.0-sc-ctc'; sys.path.insert(0,d+'/src')
import scctc
from transformers import Wav2Vec2BertConfig, Wav2Vec2BertForCTC, SeamlessM4TFeatureExtractor
cfg=Wav2Vec2BertConfig.from_pretrained(d); model=Wav2Vec2BertForCTC(cfg); scctc.from_config(model)
model.load_state_dict(load_file(d+'/model.safetensors')); model.eval()
fe=SeamlessM4TFeatureExtractor.from_pretrained(d); vocab=json.load(open(d+'/vocab.json',encoding='utf-8'))
wav,sr=sf.read(WAV,dtype='float32')
x=fe(wav,sampling_rate=16000,return_tensors='pt')['input_features']
with torch.inference_mode(): ids=model(input_features=x).logits[0].argmax(-1).tolist()
print('TEST_B',greedy(ids,vocab),flush=True)
del model; sys.path.remove(d+'/src'); sys.modules.pop('scctc',None)
d='/workspace/hfpub/fonw2v-300m'; sys.path.insert(0,d+'/src')
from omni_sc import OmniSC
c=json.load(open(d+'/ctc/omni_sc_config.json'))
m=OmniSC(c['n_vocab'],c['n_syl'],taps=c['taps'],syl_taps=c['syl_taps'],char_head=c['char_head'],cond=c['cond'],drop=0.0,mask_prob=0.0)
m.load_state_dict(load_file(d+'/ctc/model.safetensors')); m.eval(); vocab=json.load(open(d+'/ctc/vocab.json',encoding='utf-8'))
w=torch.from_numpy(wav)[None]
with torch.inference_mode(): lg,fl=m(w,torch.tensor([w.shape[1]]))
print('TEST_C',greedy(lg[0,:int(fl[0])].argmax(-1).tolist(),vocab),flush=True)
from ctc_model import CTCModel
enc=CTCModel(vocab=36); enc.load_meta(load_file(d+'/ssl/model.safetensors'))
print('TEST_C_SSL OK',flush=True)
