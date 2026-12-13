# Factorisation SVD tronquee, sans reentrainement, des 288 matrices de l'encodeur du CTC 1B fine-tune (q,k,v,o,fc1,fc2 x 48 couches).
# Taux rho = parametres conserves par matrice : rang r = rho*m*n/(m+n). La matrice tronquee U_r S_r V_r est remise en place (meme calcul
# que deux couches factorisees), puis log-probabilites FP32 de validation (3590 clips), format val_logprobs.pkl. Source en lecture seule.
import sys,csv,pickle,time,argparse,torch,numpy as np,soundfile as sf,torch.nn.functional as F
S='/workspace/zindi'; sys.path.insert(0,S+'/scripts')
from ctc_model import CTCModel
ap=argparse.ArgumentParser(); ap.add_argument('--ckpt',default=S+'/runs/c1b/best.pt'); ap.add_argument('--rhos',required=True); ap.add_argument('--gpu',type=int,default=0)
a=ap.parse_args()
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
dev=torch.device('cuda',a.gpu)
ck=torch.load(a.ckpt,map_location='cpu',weights_only=False); voc=ck['vocab']; arch=ck.get('arch') or {}
m=CTCModel(len(voc),drop=0.0,mask_prob=0.0,**arch); m.load_state_dict(ck['model']); del ck; m=m.to(dev).eval()
T=[(i,n,getattr(l,n).weight) for i,l in enumerate(m.layers) for n in ('q','k','v','o','fc1','fc2')]
ORIG={(i,n):w.detach().clone() for i,n,w in T}
t0=time.time(); SVD={}
for (i,n),w in ORIG.items():
    U,Sv,Vh=torch.linalg.svd(w.double(),full_matrices=False); SVD[(i,n)]=(U.float(),Sv.float(),Vh.float())
print('svd',len(SVD),'matrices %.0fs'%(time.time()-t0),flush=True)
lin_tot=sum(w.numel() for w in ORIG.values()); all_tot=sum(p.numel() for p in m.parameters())
rows=lambda f: list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
items=[('general',r) for r in rows('Train_reliable') if r['recommended_validation']=='1']+[('religieux',r) for r in rows('Train_religious') if r['book']=='JDG']
for rho in [float(x) for x in a.rhos.split(',')]:
    kept=0; en=[]
    with torch.no_grad():
        for i,n,w in T:
            U,Sv,Vh=SVD[(i,n)]; mo,ni=w.shape; r=max(1,int(round(rho*mo*ni/(mo+ni)))); r=min(r,Sv.numel())
            w.copy_((U[:,:r]*Sv[:r])@Vh[:r]); kept+=r*(mo+ni); e=Sv.double()**2; en.append(float(e[:r].sum()/e.sum()))
    en=np.array(en)
    print('RHO',rho,'parametres_lineaires %.1fM / %.1fM'%(kept/1e6,lin_tot/1e6),'modele_total %.1fM / %.1fM'%((all_tot-lin_tot+kept)/1e6,all_tot/1e6),
          'energie_moy %.4f min %.4f'%(en.mean(),en.min()),flush=True)
    out=[]; t1=time.time()
    with torch.no_grad():
        for j,(g,r) in enumerate(items):
            wv,sr=sf.read(S+'/data/'+r['audio_path'],dtype='float32')
            if wv.ndim>1: wv=wv.mean(1)
            wv=torch.from_numpy(wv); wv=(wv-wv.mean())/(wv.std()+1e-7)
            lg,fl=m(wv[None].to(dev),torch.tensor([len(wv)]).to(dev))
            lp=F.log_softmax(lg[0,:int(fl[0])].float(),-1).cpu().numpy().astype(np.float16)
            out.append(dict(id=r['id'],group=g,ref=r['transcription'] or '',dur=float(r['duration']),lp=lp))
    f=S+'/lm/val_logprobs_c1b_svd%d.pkl'%int(round(rho*100))
    pickle.dump({'vocab':voc,'items':out,'svd':dict(rho=rho,energie_moy=float(en.mean()),parametres=all_tot-lin_tot+kept)},open(f+'.tmp','wb')); import os; os.replace(f+'.tmp',f)
    print('ecrit',f,'%.0fs'%(time.time()-t1),flush=True)
    with torch.no_grad():
        for i,n,w in T: w.copy_(ORIG[(i,n)])
print('FIN_SVD',flush=True)
