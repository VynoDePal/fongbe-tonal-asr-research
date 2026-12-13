# Moyenne ponderee des poids de deux checkpoints w2v-BERT de meme architecture (lecture seule des sources).
# Usage : python avg_w2v.py A.pt B.pt w1,w2,... outprefix  -> outprefix{int(100*w)}/best.pt avec w = poids de A
import sys,os,torch
a,b,ws,pref=sys.argv[1],sys.argv[2],[float(x) for x in sys.argv[3].split(',')],sys.argv[4]
A=torch.load(a,map_location='cpu',weights_only=False); B=torch.load(b,map_location='cpu',weights_only=False)
assert A['vocab']==B['vocab'], 'vocab'
assert A['config']==B['config'], 'config'
ka,kb=set(A['model']),set(B['model']); assert ka==kb, (len(ka^kb),)
nf=0
for k in A['model']:
    assert A['model'][k].shape==B['model'][k].shape, k
    if not A['model'][k].is_floating_point(): nf+=1
print('cles',len(ka),'non flottantes',nf,'pas A',A.get('step'),'pas B',B.get('step'),flush=True)
for w in ws:
    sd={}
    for k,va in A['model'].items():
        vb=B['model'][k]
        sd[k]=(w*va.double()+(1-w)*vb.double()).to(va.dtype) if va.is_floating_point() else va.clone()
    out=pref+'%d'%round(100*w); os.makedirs(out,exist_ok=True)
    torch.save({'model':sd,'vocab':A['vocab'],'config':A['config'],'kind':A.get('kind'),'step':None,'avg':dict(A=a,B=b,poids_A=w)},out+'/best.pt.tmp')
    os.replace(out+'/best.pt.tmp',out+'/best.pt')
    d=max(float((sd[k].double()-A['model'][k].double()).abs().max()) for k in list(sd)[:50] if sd[k].is_floating_point())
    print('ecrit',out,'poids_w2v',w,'ecart_max_vs_w2v_50cles %.3g'%d,flush=True); del sd
print('FIN_AVG',flush=True)
