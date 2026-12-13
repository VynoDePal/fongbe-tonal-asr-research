#!/usr/bin/env python
"""Inference CPU frugale (1 thread) : audio -> transcription fongbe tonale.
Usage : python infer.py --csv {csv} --root {root} --output {output} --weights system/
Si system/lm.json existe : decodage en faisceau CTC + modele de langue KenLM (n-gramme mots)
entraine uniquement sur les transcriptions fournies par la competition.
"""
import os, ctypes
try:
    _libc=ctypes.CDLL('libc.so.6')
    _libc.mallopt(-8,1)          # M_ARENA_MAX=1
    _libc.mallopt(-3,262144)     # M_MMAP_THRESHOLD=256 Ko : gros tenseurs en mmap, rendus au systeme a la liberation
    _libc.mallopt(-1,1048576)    # M_TRIM_THRESHOLD=1 Mo
    def _trim(): _libc.malloc_trim(0)
except OSError:
    def _trim(): pass
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ.setdefault(k,'1')
import sys, csv, json, argparse, unicodedata, wave
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(1)
try: torch.set_num_interop_threads(1)
except RuntimeError: pass
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from ctc_model import CTCModel

def read_wav(p):
    with wave.open(p,'rb') as w:
        assert w.getsampwidth()==2 and w.getframerate()==16000
        x=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32)/32768.0
        if w.getnchannels()>1: x=x.reshape(-1,w.getnchannels()).mean(1)
    return x

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--csv',required=True); ap.add_argument('--root',required=True); ap.add_argument('--output',required=True)
    ap.add_argument('--weights',default=os.path.join(HERE,'system'))
    ap.add_argument('--chunk-sec',type=float,default=20.0)
    ap.add_argument('--no-lm',action='store_true',help='forcer le decodage glouton')
    ap.add_argument('--alpha',type=float); ap.add_argument('--beta',type=float); ap.add_argument('--beam',type=int)
    a=ap.parse_args()
    voc=json.load(open(os.path.join(a.weights,'vocab.json'),encoding='utf-8'))
    dec=None; beam=32
    lmcfg=os.path.join(a.weights,'lm.json')
    if not a.no_lm and os.path.exists(lmcfg):
        c=json.load(open(lmcfg,encoding='utf-8'))
        alpha=a.alpha if a.alpha is not None else c['alpha']; beta=a.beta if a.beta is not None else c['beta']
        beam=a.beam if a.beam is not None else c.get('beam',32)
        from pyctcdecode import build_ctcdecoder
        uni=open(os.path.join(a.weights,c['unigrams']),encoding='utf-8').read().split()
        dec=build_ctcdecoder(['']+voc[1:],kenlm_model_path=os.path.join(a.weights,c['kenlm']),unigrams=uni,alpha=alpha,beta=beta)
        del uni
    from torch.ao.nn.quantized.dynamic import Linear as QLinear
    m=CTCModel(len(voc),drop=0.0,mask_prob=0.0,lin=lambda i,o: QLinear(i,o,dtype=torch.qint8))
    m.load_state_dict(torch.load(os.path.join(a.weights,'model_int8.pt'),map_location='cpu',weights_only=False))
    m.eval()
    import gc; gc.collect(); _trim()
    rows=list(csv.DictReader(open(a.csv,encoding='utf-8-sig')))
    out=open(a.output,'w',encoding='utf-8',newline=''); wr=csv.writer(out); wr.writerow(['id','transcription'])
    step=int(a.chunk_sec*16000)
    with torch.inference_mode():
        for r in rows:
            x=read_wav(os.path.join(a.root,r['audio_path']))
            pieces=[]
            for s0 in range(0,max(len(x),1),step):
                seg=x[s0:s0+step]
                if len(seg)<800: continue
                w=torch.from_numpy(seg); w=(w-w.mean())/(w.std()+1e-7)
                lg,fl=m(w[None],torch.tensor([len(w)]))
                lg=lg[0,:int(fl[0])].float()
                if dec is not None:
                    lp=torch.log_softmax(lg,-1).numpy()
                    pieces.append(dec.decode(lp,beam_width=beam))
                else:
                    prev=-1; s=[]
                    for i in lg.argmax(-1).tolist():
                        if i!=prev and i!=0: s.append(voc[i])
                        prev=i
                    pieces.append(''.join(s))
            txt=unicodedata.normalize('NFC',' '.join(' '.join(pieces).split()))
            wr.writerow([r['id'],txt])
            _trim()
    out.close()

if __name__=='__main__': main()

