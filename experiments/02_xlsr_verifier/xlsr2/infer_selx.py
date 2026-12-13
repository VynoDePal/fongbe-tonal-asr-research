#!/usr/bin/env python
# Inference CPU frugale (1 thread) en deux passes.
# Passe 1 : avg70 (w2v-BERT 2.0 CTC INT8) + KenLM. Les tranches dont la marge du faisceau est faible gardent leur N-best.
# Passe 2 : modele de passe 1 libere, XLS-R 300M prolonge INT8 reclasse uniquement ces N-best par probabilite CTC exacte.
# Usage : python infer_selx.py --csv {csv} --root {root} --output {output} --weights system_w2vavg70_full --kd system_xlsr_sel
import os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import infer_w2v as W
import xlsr_int8 as X
import csv, json, math, argparse, unicodedata, gc
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(1)
LN10=math.log(10)

def exact(lp64,texts,SYM):
    ids=[[SYM[c] for c in t if c in SYM] for t in texts]; n=len(ids); T,V=lp64.shape
    L=max(1,max(len(s) for s in ids)); tg=torch.zeros(n,L,dtype=torch.long)
    for j,s in enumerate(ids):
        if s: tg[j,:len(s)]=torch.tensor(s,dtype=torch.long)
    nll=F.ctc_loss(lp64[:,None,:].expand(T,n,V).contiguous(),tg,torch.full((n,),T,dtype=torch.long),torch.tensor([len(s) for s in ids],dtype=torch.long),blank=0,reduction='none',zero_infinity=False)
    v=(-nll).numpy(); return np.where(np.isfinite(v),v,-1e4)

def ver_lp(m,seg):
    return torch.log_softmax(X.logprobs(m,seg).double(),-1)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--csv',required=True); ap.add_argument('--root',required=True); ap.add_argument('--output',required=True)
    ap.add_argument('--weights',required=True); ap.add_argument('--kd',required=True); ap.add_argument('--chunk-sec',type=float,default=20.0)
    ap.add_argument('--base-output',default=''); ap.add_argument('--stats',default='')
    a=ap.parse_args()
    from transformers import SeamlessM4TFeatureExtractor
    from pyctcdecode import build_ctcdecoder
    import kenlm
    voc=json.load(open(os.path.join(a.weights,'vocab.json'),encoding='utf-8')); SYM={s:i for i,s in enumerate(voc)}
    assert json.load(open(os.path.join(a.kd,'vocab.json'),encoding='utf-8'))==voc
    sel=json.load(open(os.path.join(a.kd,'sel.json'),encoding='utf-8'))
    c=json.load(open(os.path.join(a.weights,'lm.json'),encoding='utf-8')); beam=c.get('beam',32); K=sel.get('K',16)
    uni=open(os.path.join(a.weights,c['unigrams']),encoding='utf-8').read().split(); US=set(uni)
    dec=build_ctcdecoder(['']+voc[1:],kenlm_model_path=os.path.join(a.weights,c['kenlm']),unigrams=uni,alpha=c['alpha'],beta=c['beta']); del uni
    klm=kenlm.Model(os.path.join(a.weights,c['kenlm']))
    fe=SeamlessM4TFeatureExtractor.from_pretrained(a.weights)
    m=W.load_model(a.weights)
    rows=list(csv.DictReader(open(a.csv,encoding='utf-8-sig')))
    step=int(a.chunk_sec*16000); PIECES=[]; PEND=[]
    with torch.inference_mode():
        for ri,r in enumerate(rows):
            x=W.read_wav(os.path.join(a.root,r['audio_path'])); pieces=[]
            for s0 in range(0,max(len(x),1),step):
                seg=x[s0:s0+step]
                if len(seg)<800: continue
                lp=W.logprobs(m,fe,seg)
                texts=[]; comb=[]
                for b in dec.decode_beams(lp.numpy(),beam_width=beam):
                    t=' '.join(b[0].split())
                    if t in texts: continue
                    texts.append(t); comb.append(float(b[-1]))
                    if len(texts)>=K: break
                pieces.append(texts[0] if texts else '')
                if len(texts)>1 and comb[0]-comb[1]<=sel['margin_max']:
                    ctc=exact(torch.log_softmax(lp.double(),-1),texts,SYM)
                    base=[]
                    for t,cs in zip(texts,ctc):
                        ws=t.split(); noov=sum(1 for w in ws if w not in US)
                        lmu=LN10*(klm.score(t,bos=True,eos=True)-10.0*noov)
                        base.append(float(cs)+sel['a']*lmu+sel['b']*len(ws))
                    PEND.append((ri,len(pieces)-1,s0,texts,base))
            PIECES.append(pieces); W._trim()
    if a.base_output:
        with open(a.base_output,'w',encoding='utf-8',newline='') as f:
            wr=csv.writer(f); wr.writerow(['id','transcription'])
            for r,p in zip(rows,PIECES): wr.writerow([r['id'],unicodedata.normalize('NFC',' '.join(' '.join(p).split()))])
    del m,fe,dec,klm; gc.collect(); W._trim()
    changed=0; audio_v=0.0
    if PEND:
        km=X.load_lowmem(a.kd); gc.collect(); W._trim(); cache=(-1,None)
        with torch.inference_mode():
            for ri,pi,s0,texts,base in PEND:
                if cache[0]!=ri: cache=(ri,W.read_wav(os.path.join(a.root,rows[ri]['audio_path'])))
                seg=cache[1][s0:s0+step]; audio_v+=len(seg)/16000
                v=exact(ver_lp(km,seg),texts,SYM)
                sc=np.array(base)+sel['lam']*v; j=int(np.argmax(sc))
                if j!=0: changed+=1
                PIECES[ri][pi]=texts[j]; W._trim()
    with open(a.output,'w',encoding='utf-8',newline='') as f:
        wr=csv.writer(f); wr.writerow(['id','transcription'])
        for r,p in zip(rows,PIECES): wr.writerow([r['id'],unicodedata.normalize('NFC',' '.join(' '.join(p).split()))])
    if a.stats: json.dump(dict(tranches_reclassees=len(PEND),choix_modifies=changed,audio_verif_s=round(audio_v,1)),open(a.stats,'w'))

if __name__=='__main__': main()
