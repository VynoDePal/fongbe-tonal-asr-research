# Comparaison a pas egal (glouton, critere = general + 0.5 x religieux, plus bas = meilleur) : nouvel entrainement FonW2V
# (option B, 70 000 pas max) contre fwft1 (meme depart, 40 000 pas) et les autres modeles. Finition sur donnees fiables a part.
# Usage : fw_compare2.py [run] [finition]
import json,os,ast,sys
S='/workspace/zindi'
RUN=sys.argv[1] if len(sys.argv)>1 else 'fwft3'
FIN=sys.argv[2] if len(sys.argv)>2 else 'fwft4'
def from_metrics(r):
    f=f'{S}/runs/{r}/metrics.jsonl'; D={}
    if os.path.exists(f):
        for l in open(f):
            try: d=json.loads(l); D[int(d['step'])]=(d['general']['score'],d['religious']['score'])
            except Exception: pass
    return D
def from_log(n):
    f=f'{S}/logs/{n}.log'; D={}
    if os.path.exists(f):
        for l in open(f):
            if 'EVAL pas ' not in l or ' religieux ' not in l: continue
            try:
                s=l.split('EVAL pas ',1)[1]; g,r=s.split(' general ',1)[1].split(' religieux ',1)
                D[int(s.split()[0])]=(ast.literal_eval(g)['score'],ast.literal_eval(r.split('}')[0]+'}')['score'])
            except Exception: pass
    return D
ROWS=[(RUN,'FonW2V 70k SC+syl'),('fwft1','FonW2V fwft1 40k'),('omA','A W2V300M SC+syl'),('omB','B CTC300M SC+syl'),('omC','C tetes dediees'),('b1','Omni 300M B1'),('w2vsc','w2v-BERT SC-CTC'),('w2v','w2v-BERT CTC'),('xlsr','XLS-R 300M'),('c1b','CTC 1B'),('whisper','Whisper med.')]
D={r:(from_log(r) if r in ('omA','omB','omC') else from_metrics(r)) for r,_ in ROWS}
C=lambda x:x[0]+0.5*x[1]
for s in sorted(D[RUN]):
    vals=sorted((C(D[r][s]),n) for r,n in ROWS if s in D[r])
    print('PAS %d | %s'%(s,' | '.join('%s %.4f (%d/%d)'%(n,c,i+1,len(vals)) for i,(c,n) in enumerate(vals))))
    x=D[RUN][s]; o=D['fwft1'].get(s)
    print('   NOUVEAU general %.4f religieux %.4f%s'%(x[0],x[1],(' | ecart vs fwft1 %+.4f'%(C(x)-C(o))) if o else ''))
for r,n in ROWS:
    if D[r]:
        b=min(D[r].items(),key=lambda kv:C(kv[1])); print('MEILLEUR %s %.4f au pas %d (pas max %d)'%(n,C(b[1]),b[0],max(D[r])))
P2=from_metrics(FIN)
if P2 and D[RUN]:
    b1=min(C(v) for v in D[RUN].values())
    for s in sorted(P2): print('FINITION pas %d general %.4f religieux %.4f composite %.4f | ecart vs meilleur entrainement %+.4f'%(s,P2[s][0],P2[s][1],C(P2[s]),C(P2[s])-b1))
