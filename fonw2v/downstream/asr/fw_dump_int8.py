# Copie de /workspace/zindi/scripts/dump_val_xlsr_int8.py pour le verificateur FonW2V INT8 (fw_int8) : log-probabilites de
# validation (3590 clips) sur CPU, 1 thread par processus, RTF par clip. Export separe (fw_int8.py export). Reprise possible.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import sys, csv, json, time, pickle, argparse
import numpy as np, torch, soundfile as sf
from multiprocessing import Pool
torch.set_num_threads(1)
HERE=os.path.dirname(os.path.abspath(__file__)); S='/workspace/zindi'
sys.path.insert(0,HERE); sys.path.insert(0,S+'/scripts')
import fw_int8 as X
ap=argparse.ArgumentParser(); ap.add_argument('--sysdir',required=True); ap.add_argument('--out',required=True)
ap.add_argument('--procs',type=int,default=10); ap.add_argument('--limit',type=int,default=0); ap.add_argument('--timeout',type=float,default=900.0)
a=ap.parse_args()
if os.path.exists(a.out): sys.exit('sortie deja presente : '+a.out)
voc=json.load(open(os.path.join(a.sysdir,'vocab.json'),encoding='utf-8'))
def rows(f): return list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
items=[('general',r) for r in rows('Train_reliable') if r['recommended_validation']=='1']+[('religieux',r) for r in rows('Train_religious') if r['book']=='JDG']
if a.limit: items=items[:a.limit]
G={}
def init():
    torch.set_num_threads(1); t=time.perf_counter(); G['m']=X.load(a.sysdir); G['load']=time.perf_counter()-t
def job(j):
    g,r=items[j]; w,sr=sf.read(S+'/data/'+r['audio_path'],dtype='float32')
    if w.ndim>1: w=w.mean(1)
    t=time.perf_counter(); lp=X.logprobs(G['m'],w).numpy().astype(np.float16); el=time.perf_counter()-t
    return j,dict(id=r['id'],group=g,ref=r['transcription'] or '',dur=float(r['duration']),lp=lp),el,len(w)/16000,G['load']
PART=a.out+'.part'; DONE={}
if os.path.exists(PART):
    DONE=pickle.load(open(PART,'rb')); print('reprise',len(DONE),'clips deja faits',flush=True)
def save_part():
    pickle.dump(DONE,open(PART+'.tmp','wb')); os.replace(PART+'.tmp',PART)
todo=[j for j in range(len(items)) if items[j][1]['id'] not in DONE]
print('a faire',len(todo),flush=True)
t0=time.time(); ld=[]
if todo:
    p=Pool(a.procs,initializer=init); it=p.imap_unordered(job,todo,chunksize=1)
    for k in range(len(todo)):
        try: j,res,el,d,l=it.next(timeout=a.timeout)
        except Exception as e:
            save_part(); print('BLOCAGE',type(e).__name__,len(DONE),flush=True); p.terminate(); sys.exit(3)
        DONE[res['id']]=(res,el,d); ld.append(l)
        if k%250==0: save_part(); print('fait',k,len(todo),'%.0fs'%(time.time()-t0),flush=True)
    p.close(); p.join()
save_part()
out=[DONE[r['id']][0] for g,r in items]; tt=sum(DONE[r['id']][1] for g,r in items); au=sum(DONE[r['id']][2] for g,r in items)
if not ld: ld=[0.0]
pickle.dump({'vocab':voc,'items':out},open(a.out+'.tmp','wb')); os.replace(a.out+'.tmp',a.out)
print('FIN_XINT8',json.dumps(dict(clips=len(out),audio_s=round(au,1),rtf_modele_1thread=round(tt/au,4),chargement_s=round(float(np.mean(ld)),1),duree_s=round(time.time()-t0))),flush=True)
