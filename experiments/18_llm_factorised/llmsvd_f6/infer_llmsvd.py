#!/usr/bin/env python
# Inference CPU frugale (1 thread) d'omniASR LLM 300M v2 factorise (encodeur wav2vec2 300M + decodeur 6 couches SVD, trames x2,
# syllabes tonales du syllabeur officiel), quantifie INT8 dynamique (nn.Linear). Decodage glouton avec cache, tranches de 20 s.
# Usage : infer_llmsvd.py --csv {csv} --root {root} --output {output} --weights system_llmsvd_int8_xxx [--stats f.json]
import os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import csv, json, argparse, unicodedata, gc, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, soundfile as sf
torch.set_num_threads(1)
from ctc_model import CTCModel
import llmsvd_model as LM
class Net(nn.Module):
    def __init__(s,e,d): super().__init__(); s.enc=e; s.dec=d
def build(cfg):
    enc=CTCModel(2,drop=0.0,mask_prob=0.0); enc.head=nn.Identity()
    dec=LM.LLMDec(len(cfg['keep']),cfg['rdd'],cfg['rdf'],cfg['nemb'],cfg['nout'],cfg['stack'],ff=cfg['ff'])
    return Net(enc,dec)
def swap(mod):
    from torch.ao.nn.quantized.dynamic import Linear as QL
    for n,c in mod.named_children():
        if type(c) is nn.Linear: setattr(mod,n,QL(c.in_features,c.out_features,bias_=c.bias is not None,dtype=torch.qint8))
        else: swap(c)
def load(d):
    cfg=json.load(open(os.path.join(d,'config.json')))
    with torch.device('meta'):
        net=build(cfg)
    swap(net); net.to_empty(device='cpu')
    sd=torch.load(os.path.join(d,'model_int8.pt'),map_location='cpu',weights_only=False)
    net.load_state_dict(sd,strict=True); del sd; gc.collect(); net.eval()
    voc=json.load(open(os.path.join(d,'vocab.json'),encoding='utf-8'))
    return net,cfg,voc
def read(p):
    w,sr=sf.read(p,dtype='float32')
    if w.ndim>1: w=w.mean(1)
    if sr!=16000:
        import torchaudio.functional as AF
        w=AF.resample(torch.from_numpy(np.ascontiguousarray(w)),sr,16000).numpy()
    return w
def transcribe(net,cfg,voc,w,chunk=20.0):
    step=int(chunk*16000); pieces=[]; ntok=0
    for s0 in range(0,max(len(w),1),step):
        seg=w[s0:s0+step]
        if len(seg)<800: continue
        x=torch.from_numpy(np.ascontiguousarray(seg,dtype=np.float32)); x=F.layer_norm(x,x.shape)
        with torch.inference_mode():
            h,fl=net.enc(x[None],torch.tensor([x.shape[0]])); n=int(fl[0])
            o=net.dec.greedy(h,n,cfg['bos'],cfg['eos'],int(len(seg)/16000*8)+10,ban=(0,1))
        ntok+=len(o)
        pieces.append(' '.join(LM.unit_text(voc[t]) for t in o if t>cfg['unk']))
    return unicodedata.normalize('NFC',' '.join(' '.join(pieces).split())),ntok
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--csv',required=True); ap.add_argument('--root',required=True); ap.add_argument('--output',required=True)
    ap.add_argument('--weights',required=True); ap.add_argument('--chunk-sec',type=float,default=20.0); ap.add_argument('--stats',default='')
    a=ap.parse_args(); t0=time.time()
    net,cfg,voc=load(a.weights)
    rows=list(csv.DictReader(open(a.csv,encoding='utf-8-sig'))); res=[]; ntok=0; aud=0.0
    for r in rows:
        w=read(os.path.join(a.root,r['audio_path'])); aud+=len(w)/16000
        t,n=transcribe(net,cfg,voc,w,a.chunk_sec); ntok+=n; res.append(t)
    with open(a.output,'w',encoding='utf-8',newline='') as f:
        wr=csv.writer(f); wr.writerow(['id','transcription'])
        for r,t in zip(rows,res): wr.writerow([r['id'],t])
    if a.stats: json.dump(dict(clips=len(rows),audio_s=round(aud,1),jetons=ntok,jetons_par_s=round(ntok/max(aud,1e-6),2),temps_s=round(time.time()-t0,1),rtf=round((time.time()-t0)/max(aud,1e-6),3)),open(a.stats,'w'))
if __name__=='__main__': main()
