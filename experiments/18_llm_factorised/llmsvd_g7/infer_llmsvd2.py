#!/usr/bin/env python
# Copie de infer_llmsvd.py : decodage glouton a cache preallouee (llmsvd_fast.greedy) et malloc_trim apres chaque tranche.
# Usage : infer_llmsvd2.py --csv {csv} --root {root} --output {output} --weights system_llmsvd_int8_xxx [--stats f.json]
import os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import csv, json, argparse, unicodedata, gc, time
import numpy as np, torch, torch.nn.functional as F
import infer_llmsvd as I
import llmsvd_fast as FA
import llmsvd_model as LM
torch.set_num_threads(1)
def transcribe(net,cfg,voc,w,chunk=20.0):
    step=int(chunk*16000); pieces=[]; ntok=0
    for s0 in range(0,max(len(w),1),step):
        seg=w[s0:s0+step]
        if len(seg)<800: continue
        x=torch.from_numpy(np.ascontiguousarray(seg,dtype=np.float32)); x=F.layer_norm(x,x.shape)
        with torch.inference_mode():
            h,fl=net.enc(x[None],torch.tensor([x.shape[0]])); n=int(fl[0])
            o=FA.greedy(net.dec,h,n,cfg['bos'],cfg['eos'],int(len(seg)/16000*8)+10,ban=(0,1))
        del h,x; FA.trim(); ntok+=len(o)
        pieces.append(' '.join(LM.unit_text(voc[t]) for t in o if t>cfg['unk']))
    return unicodedata.normalize('NFC',' '.join(' '.join(pieces).split())),ntok
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--csv',required=True); ap.add_argument('--root',required=True); ap.add_argument('--output',required=True)
    ap.add_argument('--weights',required=True); ap.add_argument('--chunk-sec',type=float,default=20.0); ap.add_argument('--stats',default='')
    a=ap.parse_args(); t0=time.time()
    net,cfg,voc=I.load(a.weights); gc.collect(); FA.trim()
    rows=list(csv.DictReader(open(a.csv,encoding='utf-8-sig'))); res=[]; ntok=0; aud=0.0
    for r in rows:
        w=I.read(os.path.join(a.root,r['audio_path'])); aud+=len(w)/16000
        t,n=transcribe(net,cfg,voc,w,a.chunk_sec); ntok+=n; res.append(t); del w
    with open(a.output,'w',encoding='utf-8',newline='') as f:
        wr=csv.writer(f); wr.writerow(['id','transcription'])
        for r,t in zip(rows,res): wr.writerow([r['id'],t])
    if a.stats: json.dump(dict(clips=len(rows),audio_s=round(aud,1),jetons=ntok,temps_s=round(time.time()-t0,1),rtf=round((time.time()-t0)/max(aud,1e-6),3)),open(a.stats,'w'))
if __name__=='__main__': main()
