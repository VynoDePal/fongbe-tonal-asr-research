# Log-probas CTC par couche de w2v-BERT : tete lm_head appliquee aux sorties des couches intermediaires (aucun entrainement).
import sys,csv,pickle,random,torch,numpy as np,soundfile as sf,torch.nn.functional as F
from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertConfig, SeamlessM4TFeatureExtractor
S='/workspace/zindi'
split,out=sys.argv[1],sys.argv[2]; LAYERS=[int(v) for v in sys.argv[3].split(',')]
ck=torch.load(S+'/runs/w2v/best.pt',map_location='cpu',weights_only=False); voc=ck['vocab']
cfg=Wav2Vec2BertConfig.from_dict(ck['config']); m=Wav2Vec2BertForCTC(cfg); m.load_state_dict(ck['model']); del ck; m=m.cuda().eval()
FE=SeamlessM4TFeatureExtractor.from_pretrained(S+'/model/w2v-bert-2.0')
rows=lambda f: list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
if split=='val':
    items=[('general',r) for r in rows('Train_reliable') if r['recommended_validation']=='1']+[('religieux',r) for r in rows('Train_religious') if r['book']=='JDG']
else:
    rel=[r for r in rows('Train_reliable') if r['recommended_validation']!='1' and float(r['duration'])<=30]
    bib=[r for r in rows('Train_religious') if r['book']!='JDG' and float(r['duration'])<=30]
    rg=random.Random(0); items=[('general',r) for r in rg.sample(rel,700)]+[('religieux',r) for r in rg.sample(bib,300)]
REF=None
if split=='val':
    D=pickle.load(open(S+'/lm/val_logprobs_w2v.pkl','rb')); REF={x['id']:x['lp'] for x in D['items'][:60]}; del D
res=[]; diff=0.0; agree=[]; nh=None
with torch.no_grad():
    for j,(g,r) in enumerate(items):
        w,sr=sf.read(S+'/data/'+r['audio_path'],dtype='float32')
        if w.ndim>1: w=w.mean(1)
        x=FE(w,sampling_rate=16000,padding=False,return_tensors='pt',return_attention_mask=False)['input_features'].cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            o=m(input_features=x,output_hidden_states=True)
            hs=o.hidden_states; nh=len(hs)
            lgs={L:m.lm_head(hs[L]) for L in LAYERS}
        if j<60 and LAYERS[-1]==nh-1: diff=max(diff,float((lgs[LAYERS[-1]].float()-o.logits.float()).abs().max()))
        lp={L:F.log_softmax(lgs[L][0].float(),-1).cpu().numpy().astype(np.float16) for L in LAYERS}
        if REF is not None and r['id'] in REF:
            a=REF[r['id']].argmax(-1); b=lp[LAYERS[-1]].argmax(-1); n=min(len(a),len(b)); agree.append(float((a[:n]==b[:n]).mean()))
        res.append(dict(id=r['id'],group=g,ref=r['transcription'] or '',dur=float(r['duration']),lp=lp))
        if j%500==0: print('fait',j,len(items),flush=True)
pickle.dump({'vocab':voc,'items':res,'layers':LAYERS},open(out,'wb'))
print('hidden_states',nh,'| ecart lm_head(derniere couche) vs logits du modele',diff,'| accord argmax avec val_logprobs_w2v',round(float(np.mean(agree)),4) if agree else None)
print('FIN',len(res))
