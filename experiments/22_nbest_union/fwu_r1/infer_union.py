#!/usr/bin/env python
# Systeme union a3h + FonW2V (fwft4) INT8, inference CPU frugale (1 thread) en deux passes.
# Passe 1 : a3h (w2v-BERT SC-CTC INT8) + KenLM. Les tranches dont la marge du faisceau est faible gardent leur N-best et leurs log-probabilites.
# Passe 2 : a3h libere, fwft4 INT8 decode ces tranches avec le meme KenLM ; l'union des deux N-best est notee par
# CTC_a3h + wF x CTC_fwft4 + a x KenLM + b x nb_mots (probabilites CTC exactes des deux modeles).
# Usage : python infer_union.py --csv {csv} --root {root} --output {output} --weights system_avgsc3h_full --fw system_fwu_fw4
import os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import infer_w2v_sc as W
import fw_int8 as X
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

def nbest(dec,lp,beam,K):
    texts=[]; comb=[]
    for b in dec.decode_beams(lp,beam_width=beam):
        t=' '.join(b[0].split())
        if t in texts: continue
        texts.append(t); comb.append(float(b[-1]))
        if len(texts)>=K: break
    return texts,comb

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--csv',required=True); ap.add_argument('--root',required=True); ap.add_argument('--output',required=True)
    ap.add_argument('--weights',required=True); ap.add_argument('--fw',required=True); ap.add_argument('--chunk-sec',type=float,default=20.0)
    ap.add_argument('--stats',default='')
    a=ap.parse_args()
    from transformers import SeamlessM4TFeatureExtractor
    from pyctcdecode import build_ctcdecoder
    import kenlm
    voc=json.load(open(os.path.join(a.weights,'vocab.json'),encoding='utf-8')); SYM={s:i for i,s in enumerate(voc)}
    assert json.load(open(os.path.join(a.fw,'vocab.json'),encoding='utf-8'))==voc
    sel=json.load(open(os.path.join(a.fw,'sel.json'),encoding='utf-8'))
    c=json.load(open(os.path.join(a.weights,'lm.json'),encoding='utf-8')); beam=c.get('beam',32); K=sel.get('K',16); bfw=sel.get('beam_fw',beam)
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
                texts,comb=nbest(dec,lp.numpy(),beam,K)
                pieces.append(texts[0] if texts else '')
                if len(texts)>1 and comb[0]-comb[1]<=sel['margin_max']:
                    PEND.append((ri,len(pieces)-1,s0,texts,lp.float().numpy().copy()))
            PIECES.append(pieces); W._trim()
    del m,fe; gc.collect(); W._trim()
    def lmu(t):
        ws=t.split(); noov=sum(1 for w in ws if w not in US)
        return LN10*(klm.score(t,bos=True,eos=True)-10.0*noov)
    changed=0; audio_v=0.0; added=0
    if PEND:
        km=X.load_lowmem(a.fw); gc.collect(); W._trim(); cache=(-1,None)
        with torch.inference_mode():
            for ri,pi,s0,texts,lpa in PEND:
                if cache[0]!=ri: cache=(ri,W.read_wav(os.path.join(a.root,rows[ri]['audio_path'])))
                seg=cache[1][s0:s0+step]; audio_v+=len(seg)/16000
                lpf=X.logprobs(km,seg)
                tf,_=nbest(dec,lpf.numpy(),bfw,K)
                U=list(texts)+[t for t in tf if t not in texts]; added+=len(U)-len(texts)
                ca=exact(torch.log_softmax(torch.from_numpy(lpa).double(),-1),U,SYM)
                cf=exact(torch.log_softmax(lpf.double(),-1),U,SYM)
                sc=[float(ca[j])+sel['wF']*float(cf[j])+sel['a']*lmu(t)+sel['b']*len(t.split()) for j,t in enumerate(U)]
                j=int(np.argmax(sc))
                if U[j]!=texts[0]: changed+=1
                PIECES[ri][pi]=U[j]; W._trim()
    with open(a.output,'w',encoding='utf-8',newline='') as f:
        wr=csv.writer(f); wr.writerow(['id','transcription'])
        for r,p in zip(rows,PIECES): wr.writerow([r['id'],unicodedata.normalize('NFC',' '.join(' '.join(p).split()))])
    if a.stats: json.dump(dict(tranches_union=len(PEND),hypotheses_fwft4_ajoutees=added,choix_modifies=changed,audio_fwft4_s=round(audio_v,1)),open(a.stats,'w'))

if __name__=='__main__': main()
