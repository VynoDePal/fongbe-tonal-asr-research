# Export INT8 dynamique de w2v-BERT 2.0 CTC : Linear quantifies (convolutions ponctuelles converties en Linear).
import sys, os, json, shutil, torch, torch.nn as nn
sys.path.insert(0,'/workspace/zindi/scripts')
from infer_w2v import swap_pointwise
from transformers import Wav2Vec2BertConfig, Wav2Vec2BertForCTC
from torch.ao.nn.quantized.dynamic import Linear as QLinear
S='/workspace/zindi'
src,out,lm,uni,alpha,beta=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],float(sys.argv[5]),float(sys.argv[6])
ck=torch.load(src,map_location='cpu',weights_only=False)
cfg=Wav2Vec2BertConfig.from_dict(ck['config'])
m=Wav2Vec2BertForCTC(cfg); m.load_state_dict(ck['model']); m.eval()
voc=ck['vocab']; print('pas',ck.get('step'),'general',ck.get('general'),'religieux',ck.get('religious'),flush=True); del ck
swap_pointwise(m)
qm=torch.ao.quantization.quantize_dynamic(m,{nn.Linear},dtype=torch.qint8,inplace=True)
q={n:(mod.weight(),mod.bias()) for n,mod in qm.named_modules() if isinstance(mod,QLinear)}
f={n:p.detach().clone() for n,p in qm.named_parameters()}
f.update({n:b.detach().clone() for n,b in qm.named_buffers()})
print('couches INT8',len(q),'tenseurs FP32',len(f),'parametres FP32 %.1fM'%(sum(t.numel() for t in f.values())/1e6))
os.makedirs(out,exist_ok=True)
torch.save({'q':q,'f':f},os.path.join(out,'model_int8.pt'))
cfg.to_json_file(os.path.join(out,'config.json'),use_diff=False)
shutil.copy(S+'/model/w2v-bert-2.0/preprocessor_config.json',out)
json.dump(voc,open(os.path.join(out,'vocab.json'),'w',encoding='utf-8'),ensure_ascii=False)
shutil.copy(lm,os.path.join(out,'lm.bin')); shutil.copy(uni,os.path.join(out,'unigrams.txt'))
json.dump({'kenlm':'lm.bin','unigrams':'unigrams.txt','alpha':alpha,'beta':beta,'beam':32},open(os.path.join(out,'lm.json'),'w'))
for fn in sorted(os.listdir(out)): print(fn,os.path.getsize(os.path.join(out,fn)))
print('total octets',sum(os.path.getsize(os.path.join(out,fn)) for fn in os.listdir(out)))
