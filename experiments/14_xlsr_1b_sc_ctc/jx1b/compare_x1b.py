# Comparaison a pas egal : XLS-R 1B SC-CTC + syllabes (runs/x1b) contre les modeles entraines depuis leur modele de base.
# Critere = general + 0.5 x religieux (glouton, 3590 clips de validation, plus bas = meilleur). Lecture seule.
import json,os,sys
S='/workspace/zindi/runs'
RUNS=[('x1b','XLS-R 1B SC+syl'),('w2vsc','w2v-BERT SC-CTC'),('w2v','w2v-BERT CTC'),('xlsr','XLS-R 300M'),('c1b','CTC 1B'),('whisper','Whisper med.'),('b1','Omni 300M B1')]
D={}
for r,_ in RUNS:
    f=os.path.join(S,r,'metrics.jsonl'); D[r]={}
    if not os.path.exists(f): continue
    for l in open(f):
        try:
            d=json.loads(l); g=d['general']['score']; rr=d['religious']['score']; D[r][int(d['step'])]=(g,rr,g+0.5*rr)
        except Exception: continue
for s in sorted(D['x1b']):
    vals=sorted((D[r][s][2],n) for r,n in RUNS if s in D[r])
    rank=[n for _,n in vals].index('XLS-R 1B SC+syl')+1
    cells=' | '.join('%s %.4f'%(n,D[r][s][2]) for r,n in RUNS if s in D[r])
    print('PAS %d | %s | rang x1b %d/%d'%(s,cells,rank,len(vals)))
    x=D['x1b'][s]
    for r,n in (('w2vsc','w2v-BERT SC-CTC'),('c1b','CTC 1B')):
        if s in D[r]: print('   x1b general %.4f religieux %.4f | %s general %.4f religieux %.4f | ecart critere %+.4f'%(x[0],x[1],n,D[r][s][0],D[r][s][1],x[2]-D[r][s][2]))
for r,n in RUNS:
    if D[r]:
        b=min(D[r].items(),key=lambda kv:kv[1][2]); print('MEILLEUR %s %.4f au pas %d (pas max %d)'%(n,b[1][2],b[0],max(D[r])))
