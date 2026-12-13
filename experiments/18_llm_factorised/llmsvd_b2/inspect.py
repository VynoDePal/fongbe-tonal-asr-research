# Inventaire des poids d'omniASR-LLM-300M-v2 (lecture seule, mmap, CPU) : groupes, formes de la couche 0, nombre de couches.
import collections, torch
p='/workspace/zindi/model/omniASR-LLM-300M-v2.pt'
ck=torch.load(p,map_location='cpu',weights_only=False,mmap=True)
print('TYPE',type(ck).__name__, list(ck.keys())[:12] if isinstance(ck,dict) else '')
sd=ck
for k in ('model','state_dict'):
    if isinstance(sd,dict) and k in sd and isinstance(sd[k],dict): sd=sd[k]; print('CLE',k)
G=collections.OrderedDict()
for k,v in sd.items():
    if not hasattr(v,'shape'): continue
    t=k.split('.')[0]
    if '.layers.' in k: t=t+'.layers'
    n,c=G.get(t,(0,0)); G[t]=(n+v.numel(),c+1)
tot=sum(n for n,c in G.values())
for g,(n,c) in G.items(): print('GROUPE %-26s %9.1fM %5d tenseurs'%(g,n/1e6,c))
print('TOTAL %.1fM'%(tot/1e6),'dtype',next(v for v in sd.values() if hasattr(v,'dtype')).dtype)
for k,v in sd.items():
    if not hasattr(v,'shape'): continue
    if 'llama_decoder.layers.0.' in k or k.startswith('encoder.layers.0.') or '.layers.' not in k: print('FORME',k,tuple(v.shape))
for pre in ('llama_decoder.layers.','encoder.layers.'):
    print('COUCHES',pre,len({k[len(pre):].split('.')[0] for k in sd if k.startswith(pre)}))
