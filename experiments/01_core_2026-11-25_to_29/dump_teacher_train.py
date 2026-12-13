# Probabilites CTC du professeur 1B sur les donnees d'entrainement de B1U (fiables + Bible hors JDG + incertain filtre).
# Stockage : un fichier .bin float16 (trames x classes) et un index json {id: [offset_trames, n_trames]}.
import sys,csv,json,time,torch,numpy as np,soundfile as sf,torch.nn.functional as F
S='/workspace/zindi'; sys.path.insert(0,S+'/scripts')
from ctc_model import CTCModel
shard,nsh,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
ck=torch.load(S+'/runs/c1b/best.pt',map_location='cpu',weights_only=False); voc=ck['vocab']; arch=ck['arch']
print('professeur pas',ck.get('step'),ck.get('general'),flush=True)
m=CTCModel(len(voc),drop=0.0,mask_prob=0.0,**arch); m.load_state_dict(ck['model']); del ck; m=m.cuda().eval()
rows=lambda f: list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
keep=set(open(S+'/scripts/uncertain_keep.txt').read().split())
items=[r for r in rows('Train_reliable') if r['recommended_validation']!='1']+[r for r in rows('Train_religious') if r['book']!='JDG']+[r for r in rows('Train_uncertain') if r['id'] in keep]
items=[r for r in items if 0<float(r['duration'])<=30]
items.sort(key=lambda r:float(r['duration'])); items=items[shard::nsh]
batches=[]; cur=[]
for r in items:
    d=float(r['duration'])
    if cur and d*(len(cur)+1)>120: batches.append(cur); cur=[]
    cur.append(r)
if cur: batches.append(cur)
print('clips',len(items),'lots',len(batches),'heures %.1f'%(sum(float(r['duration']) for r in items)/3600),flush=True)
f=open(out+'.bin','wb'); idx={}; off=0; t0=time.time()
with torch.no_grad():
    for bi,b in enumerate(batches):
        ws=[]
        for r in b:
            w,sr=sf.read(S+'/data/'+r['audio_path'],dtype='float32')
            if w.ndim>1: w=w.mean(1)
            w=torch.from_numpy(w); ws.append((w-w.mean())/(w.std()+1e-7))
        L=torch.tensor([len(w) for w in ws]); W=torch.zeros(len(ws),int(L.max()))
        for j,w in enumerate(ws): W[j,:len(w)]=w
        with torch.autocast('cuda',dtype=torch.bfloat16):
            lg,fl=m(W.cuda(),L.cuda())
        lp=F.log_softmax(lg.float(),-1).cpu()
        for j,r in enumerate(b):
            a=lp[j,:int(fl[j])].numpy().astype(np.float16); f.write(a.tobytes()); idx[r['id']]=[off,int(a.shape[0])]; off+=a.shape[0]
        if bi%300==0: print('lot',bi,'/',len(batches),'%.0f s'%(time.time()-t0),flush=True)
f.close()
json.dump({'vocab':voc,'nclass':len(voc),'index':idx},open(out+'.json','w'))
print('FIN',len(idx),'trames',off,'%.0f s'%(time.time()-t0),flush=True)
