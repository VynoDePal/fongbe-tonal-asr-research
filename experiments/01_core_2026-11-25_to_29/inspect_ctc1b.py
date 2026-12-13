import torch, collections, re
sd=torch.load('/workspace/zindi/model/omniASR-CTC-1B-v2.pt',map_location='cpu',weights_only=False,mmap=True)
print('cles racine',list(sd.keys())[:6])
m=sd['model'] if 'model' in sd else sd
print('tenseurs',len(m),'parametres %.0fM'%(sum(v.numel() for v in m.values())/1e6))
lay=set()
for k in m:
    g=re.match(r'encoder\.layers\.(\d+)\.',k)
    if g: lay.add(int(g.group(1)))
print('couches encodeur',len(lay))
for k,v in m.items():
    if not k.startswith('encoder.layers.') or k.startswith('encoder.layers.0.'):
        print(k,tuple(v.shape),v.dtype)
