# Log-probas CTC par couche d'un OmniASR-CTC-300M (CTCModel) : fln + tete appliquees a la sortie de chaque couche (aucun entrainement).
import sys,csv,pickle,random,torch,numpy as np,soundfile as sf,torch.nn.functional as F
S='/workspace/zindi'; sys.path.insert(0,S+'/scripts')
from ctc_model import CTCModel
ckp,split,out=sys.argv[1],sys.argv[2],sys.argv[3]; LAYERS=[int(v) for v in sys.argv[4].split(',')]
ck=torch.load(ckp,map_location='cpu',weights_only=False); voc=ck['vocab']; arch=ck.get('arch') or {}
m=CTCModel(len(voc),drop=0.0,mask_prob=0.0,**arch); m.load_state_dict(ck['model']); del ck; m=m.cuda().eval()
NL_=len(m.layers); assert LAYERS[-1]==NL_, (LAYERS,NL_)
H={}
for L in LAYERS: m.layers[L-1].register_forward_hook(lambda mod,inp,o,L=L: H.__setitem__(L,o[0] if isinstance(o,tuple) else o))
rows=lambda f: list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
if split=='val':
    items=[('general',r) for r in rows('Train_reliable') if r['recommended_validation']=='1']+[('religieux',r) for r in rows('Train_religious') if r['book']=='JDG']
else:
    rel=[r for r in rows('Train_reliable') if r['recommended_validation']!='1' and float(r['duration'])<=30]
    bib=[r for r in rows('Train_religious') if r['book']!='JDG' and float(r['duration'])<=30]
    rg=random.Random(0); items=[('general',r) for r in rg.sample(rel,700)]+[('religieux',r) for r in rg.sample(bib,300)]
res=[]; diff=0.0
with torch.no_grad():
    for j,(g,r) in enumerate(items):
        w,sr=sf.read(S+'/data/'+r['audio_path'],dtype='float32')
        if w.ndim>1: w=w.mean(1)
        w=torch.from_numpy(w); w=(w-w.mean())/(w.std()+1e-7)
        H.clear(); lg,fl=m(w[None].cuda(),torch.tensor([len(w)]).cuda()); n=int(fl[0])
        lgs={L:m.head(m.fln(H[L])) for L in LAYERS}
        if j<60:
            d=float((lgs[LAYERS[-1]][0,:n].float()-lg[0,:n].float()).abs().max()); diff=max(diff,d)
            assert d<1e-2, ('reconstruction derniere couche',d)
        lp={L:F.log_softmax(lgs[L][0,:n].float(),-1).cpu().numpy().astype(np.float16) for L in LAYERS}
        res.append(dict(id=r['id'],group=g,ref=r['transcription'] or '',dur=float(r['duration']),lp=lp))
        if j%500==0: print('fait',j,len(items),flush=True)
pickle.dump({'vocab':voc,'items':res,'layers':LAYERS},open(out,'wb'))
print('couches',NL_,'| ecart tete(fln(couche finale)) vs logits du modele',diff)
print('FIN',len(res))
