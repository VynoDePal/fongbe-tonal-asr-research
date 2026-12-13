# Diagnostic memoire (VmRSS / VmHWM) du decodage INT8 CPU du LLM factorise sur les N clips les plus longs de val_check.csv.
# --mode orig : infer_llmsvd.transcribe (cache par torch.cat) ; --mode fast : infer_llmsvd2.transcribe (cache preallouee + trim).
import os, sys, csv, json, time, argparse, gc
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
def mem():
    d={}
    for l in open('/proc/self/status'):
        if l.startswith(('VmRSS','VmHWM')):
            k,v=l.split(':'); d[k]=round(int(v.split()[0])/1e6,3)
    return d
ap=argparse.ArgumentParser(); ap.add_argument('--weights',required=True); ap.add_argument('--mode',choices=['orig','fast'],required=True)
ap.add_argument('--n',type=int,default=25); ap.add_argument('--out',required=True); a=ap.parse_args()
import soundfile as sf
import infer_llmsvd as I
import infer_llmsvd2 as I2
S='/workspace/zindi'; P={}
P['import']=mem(); print('IMPORT',P['import'],flush=True)
t0=time.time(); net,cfg,voc=I.load(a.weights); gc.collect()
P['charge']=mem(); print('CHARGE',P['charge'],'%.1fs'%(time.time()-t0),flush=True)
rows=list(csv.DictReader(open(S+'/val_check.csv',encoding='utf-8-sig')))
rows=sorted(rows,key=lambda r:-sf.info(os.path.join(S,'data',r['audio_path'])).duration)[:a.n]
hyp=[]; aud=0.0; t1=time.time()
for j,r in enumerate(rows):
    w=I.read(os.path.join(S,'data',r['audio_path'])); aud+=len(w)/16000
    t,_=(I.transcribe if a.mode=='orig' else I2.transcribe)(net,cfg,voc,w,20.0); hyp.append(t)
    if j%5==4 or j==len(rows)-1: print('CLIP',j+1,'duree %.1fs'%(len(w)/16000),mem(),flush=True)
el=time.time()-t1; P['fin']=mem()
json.dump(dict(mode=a.mode,phases=P,pic_Go=P['fin']['VmHWM'],audio_s=round(aud,1),temps_s=round(el,1),rtf=round(el/max(aud,1e-6),3),hyp=hyp),open(a.out,'w'),ensure_ascii=False)
print('FIN',a.mode,'pic %.3f Go'%P['fin']['VmHWM'],'rtf %.3f'%(el/max(aud,1e-6)),flush=True)
