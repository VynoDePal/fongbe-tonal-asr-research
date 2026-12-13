# Comparaison a pas egal des modeles entraines depuis leur modele pre-entraine de base (meme validation 3590 clips, decodage glouton).
# Critere = general + 0.5 x religieux (plus bas = meilleur).
import json,os,sys
S='/workspace/zindi/runs'
RUNS=[('xlsr','XLS-R 300M'),('w2v','w2v-BERT 2.0'),('c1b','CTC 1B'),('whisper','Whisper medium'),('b1','OmniASR 300M (B1)')]
D={}
for r,_ in RUNS:
    f=os.path.join(S,r,'metrics.jsonl'); D[r]={}
    if not os.path.exists(f): continue
    for l in open(f):
        try: d=json.loads(l)
        except Exception: continue
        g=d['general']['score']; rr=d['religious']['score']; D[r][int(d['step'])]=(g,rr,g+0.5*rr)
xs=sorted(D['xlsr'])
only_last='--last' in sys.argv
steps=xs[-1:] if only_last else xs
def best_so_far(r,s):
    v=[D[r][k][2] for k in D[r] if k<=s]; return min(v) if v else None
print('pas   | '+' | '.join('%-18s'%n for _,n in RUNS))
for s in steps:
    cells=[]
    for r,_ in RUNS:
        v=D[r].get(s)
        cells.append('%-18s'%('%.4f (%.3f/%.3f)'%(v[2],v[0],v[1]) if v else '-')[:18] if v else '%-18s'%'-')
    vals=[(D[r][s][2],n) for r,n in RUNS if s in D[r]]
    rank=sorted(vals); pos=[n for _,n in rank].index('XLS-R 300M')+1 if s in D['xlsr'] else None
    print('%5d | '%s+' | '.join(cells)+'  -> XLS-R %s/%d'%(pos,len(vals)))
print('meilleur atteint a ce jour (pas <= %d) :'%xs[-1])
for r,n in RUNS:
    b=best_so_far(r,xs[-1]); fin=min(v[2] for v in D[r].values()) if D[r] else None
    print('  %-18s meilleur jusqu au pas %d : %s | meilleur final : %s (pas max %s)'%(n,xs[-1],'%.4f'%b if b else '-','%.4f'%fin if fin else '-',max(D[r]) if D[r] else '-'))
