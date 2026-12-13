import sys, os, json, torch, torch.nn as nn
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from ctc_model import CTCModel
ck=torch.load(sys.argv[1],map_location='cpu',weights_only=False)
voc=ck['vocab']; os.makedirs(sys.argv[2],exist_ok=True)
m=CTCModel(len(voc),drop=0.0,mask_prob=0.0); m.load_state_dict(ck['model']); m.eval()
q=torch.ao.quantization.quantize_dynamic(m,{nn.Linear},dtype=torch.qint8)
torch.save(q.state_dict(),os.path.join(sys.argv[2],'model_int8.pt'))
json.dump(voc,open(os.path.join(sys.argv[2],'vocab.json'),'w',encoding='utf-8'),ensure_ascii=False)
print('pas',ck.get('step'),'general',ck.get('general'),'religieux',ck.get('religious'))

