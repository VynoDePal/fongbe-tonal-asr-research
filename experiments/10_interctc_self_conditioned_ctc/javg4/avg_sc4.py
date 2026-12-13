# Moyennes de poids de a3h (runs/avgsc3h) avec les prolongements w2vsc4a (etape 1) et w2vsc4b (etape 2). Sources en lecture seule.
# avgsc4b = a3h + etape2 (1/2 chacun) ; avgsc4a = a3h + etape1 (1/2) ; avgsc4ab = a3h + etape1 + etape2 (1/3 chacun). Config et vocabulaire de a3h.
import os,torch
S='/workspace/zindi'
SRC={'a3h':S+'/runs/avgsc3h/best.pt','e1':S+'/runs/w2vsc4a/best.pt','e2':S+'/runs/w2vsc4b/best.pt'}
CK={n:torch.load(p,map_location='cpu',weights_only=False) for n,p in SRC.items()}
K=set(CK['a3h']['model'])
for n in ('e1','e2'):
    assert set(CK[n]['model'])==K,'cles '+n
    assert CK[n]['vocab']==CK['a3h']['vocab'],'vocab '+n
    c=CK[n]['config']; c0=CK['a3h']['config']
    assert c.get('sc_taps')==c0.get('sc_taps') and c.get('sc_cond')==c0.get('sc_cond'),'config '+n
    for k in K: assert CK[n]['model'][k].shape==CK['a3h']['model'][k].shape,k
print('cles',len(K),'pas',{n:CK[n].get('step') for n in CK},flush=True)
COMBOS={'avgsc4b':{'a3h':0.5,'e2':0.5},'avgsc4a':{'a3h':0.5,'e1':0.5},'avgsc4ab':{'a3h':1/3,'e1':1/3,'e2':1/3}}
for name,ws in COMBOS.items():
    out=S+'/runs/'+name
    assert not os.path.exists(out),'existe '+name
    sd={}
    for k,v in CK['a3h']['model'].items():
        if v.is_floating_point(): sd[k]=sum(w*CK[n]['model'][k].double() for n,w in ws.items()).to(v.dtype)
        else: sd[k]=v.clone()
    os.makedirs(out)
    torch.save({'model':sd,'vocab':CK['a3h']['vocab'],'config':CK['a3h']['config'],'kind':CK['a3h'].get('kind'),'step':None,'avg':dict(poids=ws)},out+'/best.pt.tmp')
    os.replace(out+'/best.pt.tmp',out+'/best.pt')
    d=max(float((sd[k].double()-CK['a3h']['model'][k].double()).abs().max()) for k in list(sd)[:60] if sd[k].is_floating_point())
    print('ecrit',name,ws,'ecart_max_vs_a3h %.3g'%d,flush=True); del sd
print('FIN_AVG',flush=True)
