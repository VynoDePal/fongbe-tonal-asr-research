# Moyennes de poids de a3h (runs/avgsc3h) avec la passe a taux faible w2vclean (donnees propres seules). Sources en lecture seule.
# avgcl50 = a3h 0.5 + w2vclean 0.5 ; avgcl70 = a3h 0.7 + w2vclean 0.3. Config et vocabulaire de a3h.
import os,torch
S='/workspace/zindi'
SRC={'a3h':S+'/runs/avgsc3h/best.pt','cl':S+'/runs/w2vclean/best.pt'}
CK={n:torch.load(p,map_location='cpu',weights_only=False) for n,p in SRC.items()}
K=set(CK['a3h']['model'])
assert set(CK['cl']['model'])==K,'cles cl'
assert CK['cl']['vocab']==CK['a3h']['vocab'],'vocab cl'
c=CK['cl']['config']; c0=CK['a3h']['config']
assert c.get('sc_taps')==c0.get('sc_taps') and c.get('sc_cond')==c0.get('sc_cond'),'config cl'
for k in K: assert CK['cl']['model'][k].shape==CK['a3h']['model'][k].shape,k
print('cles',len(K),'pas',{n:CK[n].get('step') for n in CK},flush=True)
COMBOS={'avgcl50':{'a3h':0.5,'cl':0.5},'avgcl70':{'a3h':0.7,'cl':0.3}}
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
