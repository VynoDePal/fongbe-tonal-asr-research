# Export INT8 dynamique (nn.Linear) d'un checkpoint du LLM factorise (train_llmsvd_long.py) vers un dossier systeme, avec controle
# FP32 / INT8 / rechargement sur 3 clips de val_check.csv. Usage : export_llmsvd.py best.pt DOSSIER
import os, sys, csv, json, time, gc
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import torch, torch.nn as nn
import infer_llmsvd as I
torch.set_num_threads(int(os.environ.get('EXPORT_THREADS','2')))
S='/workspace/zindi'
src,out=sys.argv[1],sys.argv[2]
assert not os.path.exists(out), out
ck=torch.load(src,map_location='cpu',weights_only=False)
C=ck['config']; voc=ck['vocab']; step=ck.get('step')
cfg=dict((k,C[k]) for k in ('keep','rho','stack','rdd','rdf','ff','nemb','nout','bos','eos','unk')); cfg['step']=step
net=I.build(cfg); net.enc.load_state_dict(ck['enc'],strict=True); net.dec.load_state_dict(ck['dec'],strict=True); net.eval()
print('EXPORT pas',step,'general',ck.get('general'),'religieux',ck.get('religious'),flush=True)
del ck; gc.collect()
rows=list(csv.DictReader(open(S+'/val_check.csv',encoding='utf-8-sig')))[:3]
W=[I.read(os.path.join(S,'data',r['audio_path'])) for r in rows]
def run(m):
    res=[]; t=time.time()
    for w in W: res.append(I.transcribe(m,cfg,voc,w,20.0))
    return res,time.time()-t
fp,tf=run(net)
q=torch.ao.quantization.quantize_dynamic(net,{nn.Linear},dtype=torch.qint8,inplace=False)
qt,tq=run(q)
os.makedirs(out)
torch.save(q.state_dict(),os.path.join(out,'model_int8.pt'))
json.dump(cfg,open(os.path.join(out,'config.json'),'w'))
json.dump(voc,open(os.path.join(out,'vocab.json'),'w',encoding='utf-8'),ensure_ascii=False)
del net,q; gc.collect()
tot=sum(os.path.getsize(os.path.join(out,f)) for f in os.listdir(out))
m2,c2,v2=I.load(out); rt,_=run(m2)
aud=sum(len(w) for w in W)/16000
for r,x,y in zip(rows,fp,qt):
    print('REF',(r.get('transcription') or '')[:160]); print('FP32',x[0][:160]); print('INT8',y[0][:160])
print('ACCORD',sum(x[0]==y[0] for x,y in zip(fp,qt)),'/',len(fp),'temps_fp32 %.1fs int8 %.1fs pour %.1fs audio'%(tf,tq,aud))
print('TAILLE %.1f Mo'%(tot/1e6),'RECHARGE identique',all(x[0]==y[0] for x,y in zip(qt,rt)),flush=True)
