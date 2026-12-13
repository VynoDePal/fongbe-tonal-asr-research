# FonW2V, sondes tonales, passe 2 : representations gelees des encodeurs wav2vec 2.0 SSL (fairseq2), sorties des couches
# 4..24 (avant la LayerNorm finale), moyennees par syllabe sur les segments de la passe 1 (convertis en trames Omni).
# Audio brut sans normalisation, sans masquage. Aucun gradient.
import os, sys, json, time, math, pickle, argparse, wave
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
import numpy as np, torch
HERE=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,os.path.normpath(os.path.join(HERE,'..','..','src')))
from fonw2v.training import model as M
LAYERS=[4,8,12,16,20,22,23,24]
ap=argparse.ArgumentParser()
ap.add_argument('--segs',required=True); ap.add_argument('--enc',action='append',required=True)
ap.add_argument('--orig-sha',default=''); ap.add_argument('--out',required=True)
a=ap.parse_args()
if os.path.exists(a.out+'_meta.pkl'): sys.exit('sortie deja presente : '+a.out)
dev=torch.device('cuda',0)
def log(*x): print(time.strftime('%H:%M:%S'),*x,flush=True)
P=pickle.load(open(a.segs,'rb')); items=P['items']; off=0
for it in items:
    if it.get('seg'): it['off']=off; off+=it['nsyl']
    else: it['off']=None
NS=off
def read(path):
    with wave.open(path,'rb') as w:
        assert w.getframerate()==16000 and w.getnchannels()==1 and w.getsampwidth()==2, path
        return np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32)/32768.0
def load_enc(path):
    if path.endswith('state.pt'):
        want=open(path+'.sha256').read().split()[0]
        if M.sha256_file(path)!=want: raise SystemExit('empreinte invalide : '+path)
        sd=torch.load(path,map_location='cpu',weights_only=True)['model']
        sd={k.replace('_checkpoint_wrapped_module.',''):v for k,v in sd.items()}
        return M.build_model({'checkpoint':path,'quantizer_override':None},state_dict=sd,fresh=False)
    return M.build_model({'checkpoint':path,'checkpoint_sha256':a.orig_sha or None})
from fairseq2.nn import BatchLayout
STATS={}
for spec in a.enc:
    name,path=spec.split('=',1)
    model,info=load_enc(path); model.to(dev).eval()
    log('ENCODEUR',name,json.dumps(info,default=str))
    store={}
    def mk(l):
        def h(mod,inp,out): store[l]=out if torch.is_tensor(out) else out[0]
        return h
    hooks=[model.encoder.layers[l-1].register_forward_hook(mk(l)) for l in LAYERS]
    OUT=np.lib.format.open_memmap(a.out+'_'+name+'.npy',mode='w+',dtype=np.float16,shape=(max(1,NS),len(LAYERS),1024))
    fe=model.encoder_frontend; ratios=[]; ecart=0; t0=time.time(); k=0
    with torch.inference_mode():
        for it in items:
            if it['off'] is None: continue
            x=torch.from_numpy(read(it['path']))[None].to(dev)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                lay=BatchLayout((1,x.shape[1]),[x.shape[1]],device=dev)
                seqs,lay2,_=fe.extract_features(x,lay)
                seqs,_=fe.process_features(seqs,lay2,None)
                model.encoder(seqs,lay2)
            H=torch.stack([store[l][0] for l in LAYERS]).float(); To=H.shape[1]; Tw=it['T_w']
            ratios.append(To/Tw); ecart=max(ecart,abs(To-it['n']//320))
            A0,B0=it['seg']
            A=[min(To-1,int(math.floor(v*To/Tw))) for v in A0]
            B=[min(To,max(p+1,int(math.ceil(v*To/Tw)))) for p,v in zip(A,B0)]
            cs=torch.cat([H.new_zeros(len(LAYERS),1,H.shape[-1]),H.cumsum(1)],1)
            At=torch.tensor(A,device=dev); Bt=torch.tensor(B,device=dev)
            OUT[it['off']:it['off']+it['nsyl']]=((cs[:,Bt]-cs[:,At])/(Bt-At).float()[None,:,None]).transpose(0,1).half().cpu().numpy()
            k+=1
            if k%2000==0: log(name,'clip',k,'%.0fs'%(time.time()-t0))
    OUT.flush(); del OUT
    for h in hooks: h.remove()
    del model; torch.cuda.empty_cache()
    STATS[name]=dict(info=info,clips=k,syllabes=NS,ratio_trames_moy=round(float(np.mean(ratios)),4) if ratios else None,
                     ratio_min=round(float(np.min(ratios)),4) if ratios else None,ratio_max=round(float(np.max(ratios)),4) if ratios else None,
                     ecart_max_trames_vs_n_sur_320=int(ecart),duree_s=round(time.time()-t0))
    log('RATIO',name,json.dumps({kk:v for kk,v in STATS[name].items() if kk!='info'}))
pickle.dump(dict(layers=LAYERS,items=[{kk:v for kk,v in it.items() if kk!='path'} for it in items],stats=STATS,seg_stats=P['stats']),open(a.out+'_meta.pkl','wb'))
print('FIN_EXTRACT',a.out,NS,flush=True)
