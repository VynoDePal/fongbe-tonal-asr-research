#!/usr/bin/env python
# Variantes d'inference CPU (1 thread) du LLM factorise final pour diagnostiquer l'arret premature (EOS) en INT8 :
# fp32 (best.pt sans quantification) ; int8_noout (INT8 sauf la couche de sortie dec.out en FP32) ; suffixe _mineos : EOS interdit
# tant que le nombre de syllabes est inferieur a minrate x duree de la tranche (on prend alors le 2e meilleur jeton).
import os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import csv, json, argparse, unicodedata, gc, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
import infer_llmsvd as I
import llmsvd_fast as FA
import llmsvd_model as LM
ap=argparse.ArgumentParser()
ap.add_argument('--variant',required=True); ap.add_argument('--csv',required=True); ap.add_argument('--root',required=True)
ap.add_argument('--out',required=True); ap.add_argument('--stats',required=True)
ap.add_argument('--sys',default='system_llmsvd_int8_final'); ap.add_argument('--ckpt',default='runs/llmsvd_long/best.pt')
ap.add_argument('--minrate',type=float,default=1.2)
a=ap.parse_args()
v=a.variant; mineos=v.endswith('_mineos'); base=v[:-7] if mineos else v
assert base in ('fp32','int8','int8_noout'), v
cfg=json.load(open(os.path.join(a.sys,'config.json'))); voc=json.load(open(os.path.join(a.sys,'vocab.json'),encoding='utf-8'))
if base=='int8':
    net,_,_=I.load(a.sys)
else:
    ck=torch.load(a.ckpt,map_location='cpu',weights_only=False)
    net=I.build(cfg); net.enc.load_state_dict(ck['enc'],strict=True); net.dec.load_state_dict(ck['dec'],strict=True); net.eval()
    assert ck.get('step')==cfg.get('step'), (ck.get('step'),cfg.get('step'))
    del ck; gc.collect()
    if base=='int8_noout':
        outfp=net.dec.out
        q=torch.ao.quantization.quantize_dynamic(net,{nn.Linear},dtype=torch.qint8,inplace=False)
        del net; gc.collect(); q.dec.out=outfp; net=q.eval()
FA.trim()
EOS=cfg['eos']; BOS=cfg['bos']; UNK=cfg['unk']
@torch.inference_mode()
def greedy(dec,h,n,maxn,minn):
    au=dec.audio(h,[n])[0]
    x=torch.cat((au.float(),dec.prefix.float(),dec.emb(torch.tensor([BOS])).float()))[None]
    L=x.shape[1]; cap=L+maxn+1
    COS,SIN=LM.rope_cs(torch.arange(cap))
    KB=[torch.empty(1,LM.H,cap,LM.HD) for _ in dec.layers]; VB=[torch.empty(1,LM.H,cap,LM.HD) for _ in dec.layers]
    for i,l in enumerate(dec.layers): x=FA._layer(l,x,COS[:L],SIN[:L],0,KB[i],VB[i])
    out=[]; pos=L; forced=0
    while True:
        lg=dec.out(dec.norm(x[:,-1])).float(); lg[:,0]=-float('inf'); lg[:,1]=-float('inf')
        if len(out)<minn:
            if int(lg.argmax(-1))==EOS: forced+=1
            lg[:,EOS]=-float('inf')
        t=int(lg.argmax(-1))
        if t==EOS or len(out)>=maxn: break
        out.append(t)
        x=dec.emb(torch.tensor([[t]])).float()
        for i,l in enumerate(dec.layers): x=FA._layer(l,x,COS[pos:pos+1],SIN[pos:pos+1],pos,KB[i],VB[i])
        pos+=1
    return out,forced
rows=list(csv.DictReader(open(a.csv,encoding='utf-8-sig'))); res=[]; aud=0.0; ntok=0; nforced=0; t0=time.time()
for r in rows:
    w=I.read(os.path.join(a.root,r['audio_path'])); aud+=len(w)/16000; step=20*16000; pieces=[]
    for s0 in range(0,max(len(w),1),step):
        seg=w[s0:s0+step]
        if len(seg)<800: continue
        xx=torch.from_numpy(np.ascontiguousarray(seg,dtype=np.float32)); xx=F.layer_norm(xx,xx.shape)
        with torch.inference_mode():
            h,fl=net.enc(xx[None],torch.tensor([xx.shape[0]])); n=int(fl[0])
            d=len(seg)/16000
            o,fc=greedy(net.dec,h,n,int(d*8)+10,int(a.minrate*d) if mineos else 0)
        del h,xx; FA.trim(); ntok+=len(o); nforced+=fc
        pieces.append(' '.join(LM.unit_text(voc[t]) for t in o if t>UNK))
    res.append(unicodedata.normalize('NFC',' '.join(' '.join(pieces).split())))
el=time.time()-t0
with open(a.out,'w',encoding='utf-8',newline='') as f:
    wr=csv.writer(f); wr.writerow(['id','transcription'])
    for r,t in zip(rows,res): wr.writerow([r['id'],t])
json.dump(dict(variant=v,clips=len(rows),audio_s=round(aud,1),temps_s=round(el,1),rtf=round(el/max(aud,1e-6),3),jetons=ntok,eos_forces=nforced),open(a.stats,'w'))
print('FIN',v,len(rows),'rtf %.3f'%(el/max(aud,1e-6)),'eos_forces',nforced,flush=True)
