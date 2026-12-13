# Comparaison a pas egal (glouton, critere = general + 0.5 x religieux, plus bas = meilleur) : FonW2V pas 5 000 affine (phase 1)
# contre omA (meme recette depuis omniASR-W2V-300M d'origine, audio normalise), omB, omC, B1 et les autres modeles depuis leur base.
# Phase 2 (passe a taux faible sur donnees propres) affichee a part, face au meilleur de la phase 1.
import json,os,re,ast
S='/workspace/zindi'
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
            m=re.search(r'EVAL pas (\d+) general (\{.*?\}) religieux (\{.*?\})',l)
            if m: D[int(m.group(1))]=(ast.literal_eval(m.group(2))['score'],ast.literal_eval(m.group(3))['score'])
    return D
NEW=('fwft1','FonW2V 5k SC+syl')
ROWS=[NEW,('omA','A W2V300M SC+syl'),('omB','B CTC300M SC+syl'),('omC','C tetes dediees'),('b1','Omni 300M B1'),('w2vsc','w2v-BERT SC-CTC'),('w2v','w2v-BERT CTC'),('xlsr','XLS-R 300M'),('c1b','CTC 1B'),('whisper','Whisper med.')]
D={}
for r,_ in ROWS: D[r]=from_log(r) if r in ('omA','omB','omC') else from_metrics(r)
C=lambda x:x[0]+0.5*x[1]
for s in sorted(D['fwft1']):
    vals=sorted((C(D[r][s]),n) for r,n in ROWS if s in D[r])
    print('PAS %d | %s'%(s,' | '.join('%s %.4f (%d/%d)'%(n,c,i+1,len(vals)) for i,(c,n) in enumerate(vals))))
    x=D['fwft1'][s]; o=D['omA'].get(s)
    print('   FonW2V general %.4f religieux %.4f%s'%(x[0],x[1],(' | ecart vs omA %+.4f'%(C(x)-C(o))) if o else ''))
for r,n in ROWS:
    if D[r]:
        b=min(D[r].items(),key=lambda kv:C(kv[1])); print('MEILLEUR %s %.4f au pas %d (pas max %d)'%(n,C(b[1]),b[0],max(D[r])))
P2=from_metrics('fwft2')
if P2 and D['fwft1']:
    b1=min(C(v) for v in D['fwft1'].values())
    for s in sorted(P2): print('PHASE2 pas %d general %.4f religieux %.4f composite %.4f | ecart vs meilleur phase 1 %+.4f'%(s,P2[s][0],P2[s][1],C(P2[s]),C(P2[s])-b1))
