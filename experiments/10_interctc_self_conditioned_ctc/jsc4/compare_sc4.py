# Comparaison a pas egal pour le prolongement de a3h (runs/w2vsc4a = etape 1, runs/w2vsc4b = etape 2) contre les autres prolongements SC-CTC
# au meme pas (w2vsc2 = 1er prolongement de w2vsc, w2vsc3 = 2e, w2vsch = test syllabes) et contre le point de depart a3h
# (glouton sur ses log-probabilites de validation). Critere = general + 0.5 x religieux (glouton, 3590 clips, plus bas = meilleur).
# Lecture seule, sauf le cache du score glouton de a3h.
import json,os,sys,pickle
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
RUNS=[('w2vsc4a','etape1'),('w2vsc4b','etape2'),('w2vsc2','w2vsc2'),('w2vsc3','w2vsc3'),('w2vsch','syllabes')]
def load(r):
    f=os.path.join(S,'runs',r,'metrics.jsonl'); D={}
    if not os.path.exists(f): return D
    for l in open(f):
        try: d=json.loads(l)
        except Exception: continue
        g=d['general']['score']; rr=d['religious']['score']; D[int(d['step'])]=(g,rr,g+0.5*rr)
    return D
def a3h():
    os.makedirs(S+'/diag_w2vsc4',exist_ok=True); c=S+'/diag_w2vsc4/a3h_greedy.json'
    if os.path.exists(c): return json.load(open(c))
    from score import measure
    D=pickle.load(open(S+'/lm/val_logprobs_avgsc3h.pkl','rb')); voc=D['vocab']; P={'general':[],'religieux':[]}
    for x in D['items']:
        s=[]; prev=-1
        for i in x['lp'].argmax(-1).tolist():
            if i!=prev and i!=0: s.append(voc[i])
            prev=i
        P[x['group']].append((x['ref'],' '.join(''.join(s).split())))
    g=float(measure(P['general'])['score']); r=float(measure(P['religieux'])['score'])
    o=dict(general=round(g,5),religieux=round(r,5),crit=round(g+0.5*r,5)); json.dump(o,open(c,'w')); return o
B=a3h(); D={r:load(r) for r,_ in RUNS}
print('A3H glouton general %.4f religieux %.4f critere %.4f'%(B['general'],B['religieux'],B['crit']))
steps=sorted(set(D['w2vsc4a'])|set(D['w2vsc4b']))
for s in steps:
    cells=[]
    for r,n in RUNS:
        if s in D[r]:
            g,rr,c=D[r][s]; extra=' (g %.4f r %.4f, %+.4f vs a3h)'%(g,rr,c-B['crit']) if r in ('w2vsc4a','w2vsc4b') else ''
            cells.append('%s %.4f%s'%(n,c,extra))
    print('PAS %d | %s'%(s,' | '.join(cells)))
for r,n in RUNS:
    if D[r]:
        b=min(D[r].items(),key=lambda kv:kv[1][2]); print('MEILLEUR %s %.4f au pas %d (pas max %d)'%(n,b[1][2],b[0],max(D[r])))
