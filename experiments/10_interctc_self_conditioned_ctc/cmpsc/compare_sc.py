# Comparaison a pas egal : w2v-BERT SC-CTC (runs/w2vsc) contre les modeles entraines depuis leur modele de base.
# Critere = general + 0.5 x religieux (glouton, 3590 clips de validation, plus bas = meilleur). Lecture seule.
import json,os,sys
S='/workspace/zindi/runs'
RUNS=[('w2vsc','w2v-BERT SC-CTC'),('w2v','w2v-BERT CTC'),('xlsr','XLS-R 300M'),('c1b','CTC 1B'),('whisper','Whisper med.'),('b1','Omni 300M B1')]
D={}
for r,_ in RUNS:
    f=os.path.join(S,r,'metrics.jsonl'); D[r]={}
    if not os.path.exists(f): continue
    for l in open(f):
        try: d=json.loads(l)
        except Exception: continue
        g=d['general']['score']; rr=d['religious']['score']; D[r][int(d['step'])]=(g,rr,g+0.5*rr)
steps=sorted(D['w2vsc'])
if '--last' in sys.argv: steps=steps[-1:]
for s in steps:
    vals=sorted((D[r][s][2],n) for r,n in RUNS if s in D[r])
    rank=[n for _,n in vals].index('w2v-BERT SC-CTC')+1
    cells=' | '.join('%s %.4f'%(n,D[r][s][2]) for r,n in RUNS if s in D[r])
    print('PAS %d | %s | rang SC %d/%d'%(s,cells,rank,len(vals)))
    if s in D['w2v']: print('   SC general %.4f religieux %.4f | w2v CTC general %.4f religieux %.4f'%(D['w2vsc'][s][0],D['w2vsc'][s][1],D['w2v'][s][0],D['w2v'][s][1]))
for r,n in RUNS:
    if D[r]:
        b=min(D[r].items(),key=lambda kv:kv[1][2]); print('MEILLEUR %s %.4f au pas %d (pas max %d)'%(n,b[1][2],b[0],max(D[r])))
