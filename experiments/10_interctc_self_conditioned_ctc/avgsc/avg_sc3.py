# Moyenne de poids de w2vsc2, w2vsc3 et w2vsch (branche syllabique retiree). Sources en lecture seule.
# Combinaisons : avgsc23 (sc2+sc3), avgsc3h (sc3+sch), avgsc23h (sc2+sc3+sch, 1/3 chacun). Config et vocabulaire de w2vsc2.
import os,torch
S='/workspace/zindi'
SRC={'sc2':S+'/runs/w2vsc2/best.pt','sc3':S+'/runs/w2vsc3/best.pt','sch':S+'/runs/w2vsch/best.pt'}
CK={n:torch.load(p,map_location='cpu',weights_only=False) for n,p in SRC.items()}
K=set(CK['sc2']['model'])
assert set(CK['sc3']['model'])==K,'cles sc3'
HK=set(CK['sch']['model']); drop=sorted(k for k in HK if 'sc_syl' in k)
assert HK-set(drop)==K,'cles sch'
assert CK['sc3']['vocab']==CK['sc2']['vocab']==CK['sch']['vocab'],'vocab'
c2=CK['sc2']['config']
for n in ('sc3','sch'):
    c=CK[n]['config']; assert c.get('sc_taps')==c2.get('sc_taps') and c.get('sc_cond')==c2.get('sc_cond'),n
print('cles',len(K),'retirees_sch',drop,'pas',{n:CK[n].get('step') for n in CK},flush=True)
for k in K:
    for n in ('sc3','sch'): assert CK[n]['model'][k].shape==CK['sc2']['model'][k].shape,k
COMBOS={'avgsc23':{'sc2':0.5,'sc3':0.5},'avgsc3h':{'sc3':0.5,'sch':0.5},'avgsc23h':{'sc2':1/3,'sc3':1/3,'sch':1/3}}
for name,ws in COMBOS.items():
    sd={}
    for k,v in CK['sc2']['model'].items():
        if v.is_floating_point(): sd[k]=sum(w*CK[n]['model'][k].double() for n,w in ws.items()).to(v.dtype)
        else: sd[k]=v.clone()
    out=S+'/runs/'+name; os.makedirs(out,exist_ok=True)
    torch.save({'model':sd,'vocab':CK['sc2']['vocab'],'config':c2,'kind':CK['sc2'].get('kind'),'step':None,'avg':dict(poids=ws)},out+'/best.pt.tmp')
    os.replace(out+'/best.pt.tmp',out+'/best.pt')
    d=max(float((sd[k].double()-CK['sc2']['model'][k].double()).abs().max()) for k in list(sd)[:60] if sd[k].is_floating_point())
    print('ecrit',name,ws,'ecart_max_vs_sc2 %.3g'%d,flush=True); del sd
print('FIN_AVG',flush=True)
