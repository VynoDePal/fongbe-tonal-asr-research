# Comparaison a pas egal : w2v-BERT 2.0 SC-CTC + syllabes depuis le modele de base (runs/w2vsy) contre w2vsc (meme recette sans syllabes)
# et les autres modeles entraines depuis leur modele de base. Critere = general + 0.5 x religieux (glouton, plus bas = meilleur). Lecture seule.
import json,os,sys
S='/workspace/zindi/runs'
RUNS=[('w2vsy','w2v-BERT SC+syl'),('w2vsc','w2v-BERT SC-CTC'),('w2v','w2v-BERT CTC'),('omB','Omni 300M SC+syl'),('xlsr','XLS-R 300M'),('c1b','CTC 1B'),('whisper','Whisper med.'),('b1','Omni 300M B1')]
D={}
for r,_ in RUNS:
    f=os.path.join(S,r,'metrics.jsonl'); D[r]={}
    if not os.path.exists(f): continue
    for l in open(f):
        try:
            d=json.loads(l); g=d['general']['score']; rr=d['religious']['score']; D[r][int(d['step'])]=(g,rr,g+0.5*rr)
        except Exception: continue
steps=sorted(D['w2vsy'])
if '--last' in sys.argv: steps=steps[-2:]
for s in steps:
    vals=sorted((D[r][s][2],n) for r,n in RUNS if s in D[r])
    rk=[n for _,n in vals].index('w2v-BERT SC+syl')+1
    print('PAS %d | %s | rang %d/%d'%(s,' | '.join('%s %.4f'%(n,c) for c,n in vals),rk,len(vals)))
    x=D['w2vsy'][s]; w=D['w2vsc'].get(s)
    if w: print('   SC+syl general %.4f religieux %.4f | w2vsc general %.4f religieux %.4f | ecart critere %+.4f'%(x[0],x[1],w[0],w[1],x[2]-w[2]))
for r,n in RUNS:
    if D[r]:
        b=min(D[r].items(),key=lambda kv:kv[1][2]); print('MEILLEUR %s %.4f au pas %d (pas max %d)'%(n,b[1][2],b[0],max(D[r])))
