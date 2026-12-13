# Comparaison a pas egal : Omni 300M SC-CTC + syllabes (A = depart W2V 300M, B = depart CTC 300M v2, C = tetes dediees)
# contre B1 et les autres modeles entraines depuis leur modele de base. Critere = general + 0.5 x religieux (glouton, plus bas = meilleur).
import json,os
S='/workspace/zindi/runs'
NEW=[('omA','A W2V300M SC+syl'),('omB','B CTC300M SC+syl'),('omC','C tetes dediees')]
OLD=[('b1','Omni 300M B1'),('w2vsc','w2v-BERT SC-CTC'),('w2v','w2v-BERT CTC'),('xlsr','XLS-R 300M'),('c1b','CTC 1B'),('whisper','Whisper med.')]
D={}
for r,_ in NEW+OLD:
    f=os.path.join(S,r,'metrics.jsonl'); D[r]={}
    if not os.path.exists(f): continue
    for l in open(f):
        try:
            d=json.loads(l); g=d['general']['score']; rr=d['religious']['score']; D[r][int(d['step'])]=(g,rr,g+0.5*rr)
        except Exception: continue
steps=sorted(set(s for r,_ in NEW for s in D[r]))
for s in steps:
    vals=sorted((D[r][s][2],n) for r,n in NEW+OLD if s in D[r])
    print('PAS %d | %s'%(s,' | '.join('%s %.4f (%d/%d)'%(n,c,[x for _,x in vals].index(n)+1,len(vals)) for c,n in vals)))
    for r,n in NEW:
        if s in D[r]:
            x=D[r][s]; b=D['b1'].get(s)
            print('   %s general %.4f religieux %.4f%s'%(n,x[0],x[1],(' | ecart vs B1 %+.4f'%(x[2]-b[2])) if b else ''))
for r,n in NEW+OLD:
    if D[r]:
        b=min(D[r].items(),key=lambda kv:kv[1][2]); print('MEILLEUR %s %.4f au pas %d (pas max %d)'%(n,b[1][2],b[0],max(D[r])))
