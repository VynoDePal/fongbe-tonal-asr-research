# Decoupage sans fuite pour les sondes : validation en reglage / test / confirmation (par locuteur pour le general,
# par chapitre des Juges pour le religieux), exclusion des doublons, ensembles d'entrainement des sondes A et B.
import csv, json, random, collections, sys, argparse
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import tokens
ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); ap.add_argument('--n-probe',type=int,default=8000); ap.add_argument('--seed',type=int,default=20261129)
a=ap.parse_args(); rg=random.Random(a.seed)
def rows(f): return list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
def key(t): return ' '.join(tokens(t or '',False))
rel=rows('Train_reliable'); bib=rows('Train_religious'); unc=rows('Train_uncertain')
valg=[r for r in rel if r['recommended_validation']=='1']; valr=[r for r in bib if r['book']=='JDG']
PROPS=(('tune',0.35),('test',0.35),('confirm',0.30))
def assign(cnt):
    us=sorted(cnt); rg.shuffle(us); us.sort(key=lambda u:-cnt[u]); tot=sum(cnt.values()); load={s:0 for s,_ in PROPS}; out={}
    for u in us:
        s=min(PROPS,key=lambda sp: load[sp[0]]/(sp[1]*tot))[0]; out[u]=s; load[s]+=cnt[u]
    return out,load
SA,LG=assign(collections.Counter(r['speaker_id'] for r in valg)); CA,LR=assign(collections.Counter(r['chapter'] for r in valr))
TRK=set(key(r['transcription']) for r in rel if r['recommended_validation']!='1')|set(key(r['transcription']) for r in bib if r['book']!='JDG')
V=[dict(id=r['id'],group='general',unit=r['speaker_id'],split=SA[r['speaker_id']],k=key(r['transcription'])) for r in valg]
V+=[dict(id=r['id'],group='religieux',unit='JDG_'+r['chapter'],split=CA[r['chapter']],k=key(r['transcription'])) for r in valr]
ks=collections.defaultdict(set)
for v in V: ks[v['k']].add(v['split'])
seen=set(); excl=collections.Counter()
for v in V:
    why=None
    if not v['k']: why='reference_vide'
    elif v['k'] in TRK: why='transcription_presente_en_entrainement_ctc'
    elif len(ks[v['k']])>1: why='doublon_entre_ensembles'
    elif v['k'] in seen: why='doublon_meme_ensemble'
    seen.add(v['k']); v['split_origine']=v['split']
    if why: v['split']='exclu'; v['exclusion']=why; excl[why]+=1
VK=set(v['k'] for v in V)
keep=set(open(S+'/scripts/uncertain_keep.txt').read().split())
candA=sorted([r for r in rel if r['recommended_validation']!='1' and float(r['duration'])<=30 and key(r['transcription']) and key(r['transcription']) not in VK],key=lambda r:r['id'])
candB=sorted([r for r in unc if r['id'] in keep and float(r['duration'])<=30 and key(r['transcription']) and key(r['transcription']) not in VK],key=lambda r:r['id'])
PA=rg.sample(candA,min(a.n_probe,len(candA))); PB=rg.sample(candB,min(a.n_probe,len(candB)))
vsp=set(r['speaker_id'] for r in valg)|{'BIBLE_L01'}
summ=dict(seed=a.seed,general_par_ensemble=LG,religieux_par_ensemble=LR,
    locuteurs={s:sorted(u for u,x in SA.items() if x==s) for s,_ in PROPS},chapitres={s:sorted(u for u,x in CA.items() if x==s) for s,_ in PROPS},
    clips={s:dict(general=sum(1 for v in V if v['split']==s and v['group']=='general'),religieux=sum(1 for v in V if v['split']==s and v['group']=='religieux')) for s in ('tune','test','confirm','exclu')},
    exclusions=dict(excl),
    sonde_A=dict(clips=len(PA),heures=round(sum(float(r['duration']) for r in PA)/3600,1),locuteurs=len(set(r['speaker_id'] for r in PA)),locuteurs_de_validation=len(set(r['speaker_id'] for r in PA)&vsp),source='Train_reliable hors validation, sans Bible, vu par l encodeur'),
    sonde_B=dict(clips=len(PB),heures=round(sum(float(r['duration']) for r in PB)/3600,1),locuteurs=len(set(r['speaker_id'] for r in PB)),locuteurs_de_validation=len(set(r['speaker_id'] for r in PB)&vsp),source='Train_uncertain filtre (uncertain_keep), jamais vu par l encodeur'))
json.dump(dict(summary=summ,val=[{k:v[k] for k in v if k!='k'} for v in V],probe_A=[r['id'] for r in PA],probe_B=[r['id'] for r in PB]),open(a.out,'w'),ensure_ascii=False,indent=1)
print(json.dumps(summ,ensure_ascii=False))
print('FIN_SPLIT')
