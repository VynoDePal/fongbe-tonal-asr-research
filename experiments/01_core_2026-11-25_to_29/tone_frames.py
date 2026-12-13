# Pistes acoustiques (tone_lib.frame_tracks) des clips deja alignes pour les sondes. Confirmation jamais lue.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys,csv,json,pickle,time,argparse
import numpy as np, soundfile as sf, torch
torch.set_num_threads(1)
from multiprocessing import Pool
S='/workspace/zindi'; sys.path.insert(0,S+'/scripts')
from tone_lib import frame_tracks, nframes, NF
ap=argparse.ArgumentParser(); ap.add_argument('--meta',required=True); ap.add_argument('--out',required=True); ap.add_argument('--limit',type=int,default=0); ap.add_argument('--procs',type=int,default=14)
a=ap.parse_args(); t0=time.time()
def log(*x): print(time.strftime('%H:%M:%S'),*x,flush=True)
items=[it for it in pickle.load(open(a.meta,'rb'))['items'] if it.get('ref_seg')]
if a.limit: items=items[:a.limit]
SPL=json.load(open(S+'/diag_probe/split.json')); CONF={c['id'] for c in SPL['val'] if c['split']=='confirm'}
assert not CONF & {it['id'] for it in items}, 'confirmation'
PATH={}
for f in ('Train_reliable','Train_religious','Train_uncertain'):
    for r in csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')): PATH[r['id']]=S+'/data/'+r['audio_path']
T=[nframes(sf.info(PATH[it['id']]).frames) for it in items]; offs=np.concatenate([[0],np.cumsum(T)]).astype(np.int64)
mem=np.lib.format.open_memmap(a.out+'_frames.npy',mode='w+',dtype=np.float32,shape=(int(offs[-1]),NF))
def init(): torch.set_num_threads(1)
def job(k):
    w,sr=sf.read(PATH[items[k]['id']],dtype='float32')
    if w.ndim>1: w=w.mean(1)
    assert sr==16000
    F=frame_tracks(w); assert F.shape[0]==T[k],(F.shape,T[k]); return k,F
log('clips',len(items),'trames',int(offs[-1]))
with Pool(a.procs,initializer=init) as p:
    for j,(k,F) in enumerate(p.imap_unordered(job,range(len(items)),chunksize=4)):
        mem[offs[k]:offs[k+1]]=F
        if j%1000==0: log('clip',j,'/',len(items),'%.0fs'%(time.time()-t0))
mem.flush()
fp=np.asarray(mem[:,0]); fa=np.asarray(mem[:,2]); sa=np.asarray(mem[:,3]); vp=fp>0; va=sa>0.5; both=vp&va
dd=12*np.log2(np.maximum(fa[both],1)/np.maximum(fp[both],1))
st=dict(clips=len(items),trames=int(offs[-1]),voisement_praat_pct=round(100*float(vp.mean()),1),voisement_autocorr_pct=round(100*float(va.mean()),1),
    accord_voisement_pct=round(100*float((vp==va).mean()),1),ecart_le_1_demi_ton_pct=round(100*float((np.abs(dd)<1).mean()),1) if len(dd) else None,
    erreurs_octave_pct=round(100*float((np.abs(np.abs(dd)-12)<1.5).mean()),1) if len(dd) else None,duree_s=round(time.time()-t0))
pickle.dump(dict(meta=a.meta,offs={it['id']:(int(offs[k]),int(T[k])) for k,it in enumerate(items)},stats=st),open(a.out+'_offs.pkl','wb'))
print('FIN_FRAMES',json.dumps(st),flush=True)
