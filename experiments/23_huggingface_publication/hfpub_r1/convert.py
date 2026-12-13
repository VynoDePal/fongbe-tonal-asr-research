# Conversion des checkpoints FP32 en safetensors (sans etat d'optimiseur), avec verification de chargement strict.
import os,sys,json,torch
from safetensors.torch import save_file, load_file
S='/workspace/zindi'; sys.path.insert(0,S+'/scripts')
H='/workspace/hfpub'; B=H+'/fongbe-w2v-bert-2.0-sc-ctc'; C=H+'/fonw2v-300m'
def save(sd,path):
    t={k:v.detach().clone().contiguous() for k,v in sd.items() if torch.is_tensor(v)}
    save_file(t,path,metadata={'format':'pt'})
    return len(t),sum(v.numel() for v in t.values() if v.is_floating_point())
def jdump(o,p): json.dump(o,open(p,'w',encoding='utf-8'),indent=1,ensure_ascii=False,default=str)
META=('step','epoch','general','religious','args')
# 1. w2v-BERT 2.0 SC-CTC (w2vclean)
ck=torch.load(S+'/runs/w2vclean/best.pt',map_location='cpu',weights_only=False)
print('B_CLES',[k for k in ck if k!='model'],flush=True)
from transformers import Wav2Vec2BertConfig, Wav2Vec2BertForCTC
import scctc
cfg=Wav2Vec2BertConfig.from_dict(ck['config']); cfg._name_or_path='facebook/w2v-bert-2.0'
cfg.to_json_file(B+'/config.json',use_diff=False)
n,p=save(ck['model'],B+'/model.safetensors')
jdump(ck['vocab'],B+'/vocab.json'); jdump({k:ck[k] for k in META if k in ck},B+'/training_meta.json')
del ck
m=Wav2Vec2BertForCTC(cfg); scctc.from_config(m); m.load_state_dict(load_file(B+'/model.safetensors'),strict=True)
print('B_OK tenseurs',n,'parametres %.1fM'%(p/1e6),'sc_taps',cfg.sc_taps,flush=True); del m
# 2. FonW2V affine (fwft4, OmniSC)
ck=torch.load(S+'/runs/fwft4/best.pt',map_location='cpu',weights_only=False)
print('C_CLES',[k for k in ck if k!='model'],flush=True)
o=dict(ck['omni_sc']); o['n_vocab']=len(ck['vocab']); o['no_norm']=bool(ck['args'].get('no_norm',False))
n,p=save(ck['model'],C+'/ctc/model.safetensors')
jdump(o,C+'/ctc/omni_sc_config.json'); jdump(ck['vocab'],C+'/ctc/vocab.json'); jdump(ck['syl_vocab'],C+'/ctc/syl_vocab.json')
jdump({k:ck[k] for k in META if k in ck},C+'/ctc/training_meta.json')
del ck
from omni_sc import OmniSC
m=OmniSC(o['n_vocab'],o['n_syl'],taps=o['taps'],syl_taps=o['syl_taps'],char_head=o['char_head'],cond=o['cond'],drop=0.0,mask_prob=0.0)
m.load_state_dict(load_file(C+'/ctc/model.safetensors'),strict=True)
print('C_CTC_OK tenseurs',n,'parametres %.1fM'%(p/1e6),'config',json.dumps(o),flush=True); del m
# 3. FonW2V auto-supervise (pas 5 000)
ck=torch.load('/workspace/fonw2v/runs/stage3/ckpt_step005000/state.pt',map_location='cpu',weights_only=False)
print('C_SSL_CLES',[k for k in ck if k not in ('model','optimizer','rng')],flush=True)
sd=ck['model']; n,p=save(sd,C+'/ssl/model.safetensors')
jdump(ck.get('config'),C+'/ssl/training_config.json'); jdump({'step':ck.get('step'),'metrics':ck.get('metrics'),'version':ck.get('version'),'world':ck.get('world')},C+'/ssl/training_meta.json')
from ctc_model import CTCModel
c=CTCModel(36); c.load_meta(load_file(C+'/ssl/model.safetensors'))
print('C_SSL_OK tenseurs',n,'parametres %.1fM'%(p/1e6),'chargement encodeur CTCModel.load_meta OK',flush=True)
print('CONVERSION_OK',flush=True)
