# Moyenne ponderee de deux checkpoints w2v-BERT de meme architecture (lecture seule). Config de A conservee ;
# les differences de config (hors architecture) sont signalees. Usage : python avg2_w2v.py A.pt B.pt w1,w2 outprefix
import sys,os,torch
a,b,ws,pref=sys.argv[1],sys.argv[2],[float(x) for x in sys.argv[3].split(',')],sys.argv[4]
A=torch.load(a,map_location='cpu',weights_only=False); B=torch.load(b,map_location='cpu',weights_only=False)
assert A['vocab']==B['vocab'], 'vocab'
diff=sorted(k for k in set(A['config'])|set(B['config']) if A['config'].get(k)!=B['config'].get(k))
print('cles de config differentes',diff,flush=True)
ARCH=('hidden_size','num_hidden_layers','num_attention_heads','intermediate_size','vocab_size','conv_depthwise_kernel_size','feature_projection_input_dim','position_embeddings_type')
assert not [k for k in diff if k in ARCH], 'architecture differente'
ka,kb=set(A['model']),set(B['model']); assert ka==kb, (len(ka^kb),)
for k in A['model']: assert A['model'][k].shape==B['model'][k].shape, k
print('cles',len(ka),'pas B',B.get('step'),flush=True)
for w in ws:
    sd={}
    for k,va in A['model'].items():
        vb=B['model'][k]
        sd[k]=(w*va.double()+(1-w)*vb.double()).to(va.dtype) if va.is_floating_point() else va.clone()
    out=pref+'%d'%round(100*w); os.makedirs(out,exist_ok=True)
    torch.save({'model':sd,'vocab':A['vocab'],'config':A['config'],'kind':A.get('kind'),'step':None,'avg':dict(A=a,B=b,poids_A=w)},out+'/best.pt.tmp')
    os.replace(out+'/best.pt.tmp',out+'/best.pt')
    print('ecrit',out,'poids_A',w,flush=True); del sd
print('FIN_AVG',flush=True)
