#!/usr/bin/env python
"""Combinaison CPU frugale (1 thread) : CTC caracteres + tete syllabique, chacun avec son n-gramme.
Deux passes sequentielles : un seul modele en memoire a la fois. Pour chaque clip, on garde la
transcription syllabique si son score acoustique moyen depasse celui des caracteres de plus de thr.
Usage : python infer_combo.py --csv {csv} --root {root} --output {output} --weights system_combo
"""
import os, ctypes
try:
    _libc=ctypes.CDLL('libc.so.6')
    _libc.mallopt(-8,1); _libc.mallopt(-3,262144); _libc.mallopt(-1,1048576)
    def _trim(): _libc.malloc_trim(0)
except OSError:
    def _trim(): pass
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ.setdefault(k,'1')
import sys, csv, json, argparse, unicodedata, wave, gc
import numpy as np, torch
torch.set_num_threads(1)
try: torch.set_num_interop_threads(1)
except RuntimeError: pass
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from ctc_model import CTCModel
TONE={'1':chr(0x301),'2':chr(0x300),'3':chr(0x30c),'4':chr(0x302),'5':chr(0x304)}
VOW=set('aeiou'+chr(0x25b)+chr(0x254)+chr(0x259))
def syl2text(s):
    base=s.rstrip('0123456789'); marks=''.join(TONE.get(d,'') for d in s[len(base):])
    b=unicodedata.normalize('NFD',base)
    for k,c in enumerate(b):
        if c in VOW: return unicodedata.normalize('NFC',b[:k+1]+marks+b[k+1:])
    return unicodedata.normalize('NFC',b+marks)
def read_wav(p):
    with wave.open(p,'rb') as w:
        assert w.getsampwidth()==2 and w.getframerate()==16000
        x=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32)/32768.0
        if w.getnchannels()>1: x=x.reshape(-1,w.getnchannels()).mean(1)
    return x
def run_pass(wdir,kind,rows,root,cfg,chunk_sec):
    voc=json.load(open(os.path.join(wdir,'vocab.json'),encoding='utf-8'))
    from pyctcdecode import build_ctcdecoder
    uni=open(os.path.join(wdir,'unigrams.txt'),encoding='utf-8').read().split()
    labels=(['']+voc[1:]) if kind=='char' else (['']+[chr(0x2581)+s for s in voc[2:]])
    dec=build_ctcdecoder(labels,kenlm_model_path=os.path.join(wdir,'lm.bin'),unigrams=uni,alpha=cfg[kind]['alpha'],beta=cfg[kind]['beta'])
    del uni
    from torch.ao.nn.quantized.dynamic import Linear as QLinear
    m=CTCModel(len(voc),drop=0.0,mask_prob=0.0,lin=lambda i,o: QLinear(i,o,dtype=torch.qint8))
    m.load_state_dict(torch.load(os.path.join(wdir,'model_int8.pt'),map_location='cpu',weights_only=False)); m.eval()
    gc.collect(); _trim()
    out={}; step=int(chunk_sec*16000)
    with torch.inference_mode():
        for r in rows:
            x=read_wav(os.path.join(root,r['audio_path'])); pieces=[]; ls=0.0; T=0
            for s0 in range(0,max(len(x),1),step):
                seg=x[s0:s0+step]
                if len(seg)<800: continue
                w=torch.from_numpy(seg); w=(w-w.mean())/(w.std()+1e-7)
                lg,fl=m(w[None],torch.tensor([len(w)]))
                lp=torch.log_softmax(lg[0,:int(fl[0])].float(),-1).numpy()
                if kind=='syl':
                    mm=np.delete(lp,1,axis=1); mm[:,0]=np.logaddexp(lp[:,0],lp[:,1]); lp=mm
                b=dec.decode_beams(lp,beam_width=cfg['beam'],prune_history=True)[0]
                pieces.append(b[0]); ls+=float(b[3]); T+=lp.shape[0]
            txt=' '.join(' '.join(pieces).split())
            if kind=='syl': txt=' '.join(syl2text(s) for s in txt.split())
            out[r['id']]=(unicodedata.normalize('NFC',txt),ls/max(T,1))
            _trim()
    del m,dec; gc.collect(); _trim()
    return out
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--csv',required=True); ap.add_argument('--root',required=True); ap.add_argument('--output',required=True)
    ap.add_argument('--weights',default=os.path.join(HERE,'system_combo'))
    ap.add_argument('--chunk-sec',type=float,default=20.0); ap.add_argument('--thr',type=float)
    a=ap.parse_args()
    cfg=json.load(open(os.path.join(a.weights,'combo.json'),encoding='utf-8'))
    thr=a.thr if a.thr is not None else cfg['thr']
    rows=list(csv.DictReader(open(a.csv,encoding='utf-8-sig')))
    Cr=run_pass(os.path.join(a.weights,'char'),'char',rows,a.root,cfg,a.chunk_sec)
    Sr=run_pass(os.path.join(a.weights,'syl'),'syl',rows,a.root,cfg,a.chunk_sec)
    out=open(a.output,'w',encoding='utf-8',newline=''); wr=csv.writer(out); wr.writerow(['id','transcription'])
    for r in rows:
        c=Cr[r['id']]; s=Sr[r['id']]
        wr.writerow([r['id'],s[0] if (s[1]-c[1])>thr else c[0]])
    out.close()
if __name__=='__main__': main()
