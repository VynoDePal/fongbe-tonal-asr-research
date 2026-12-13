# Comparaison a pas cumule : LLM factorise prolonge (runs/llmsvd_long2, pas + 20000) contre l'entrainement precedent et les modeles
# entraines au-dela de 20000 pas. Critere = general + 0.5 x religieux (glouton, plus bas = meilleur). Lecture seule.
import json,os,re,ast,sys
Z='/workspace/zindi'
RX=re.compile(r'EVAL pas ([0-9]+) general ([{][^}]*[}]) religieux ([{][^}]*[}])')
def load(p,off=0):
    out={}; f=os.path.join(Z,p)
    if not os.path.exists(f): return out
    for l in open(f,encoding='utf-8',errors='replace'):
        try:
            if p.endswith('.jsonl'):
                d=json.loads(l); s=int(d['step']); g=d['general']['score']; r=d['religious']['score']
            else:
                m=RX.search(l)
                if not m: continue
                s=int(m.group(1)); g=ast.literal_eval(m.group(2))['score']; r=ast.literal_eval(m.group(3))['score']
            if s<100: continue
            out[s+off]=(g,r,g+0.5*r)
        except Exception:
            continue
    return out
RUNS=[('llm2','LLM factorise prolonge','runs/llmsvd_long2/metrics.jsonl',20000),('llm','LLM factorise','runs/llmsvd_long/metrics.jsonl',0),
      ('w2vsc','w2v-BERT SC-CTC','runs/w2vsc/metrics.jsonl',0),('w2vsy','w2v-BERT SC+syl','logs/w2vsy.log',0),('xlsr','XLS-R 300M','runs/xlsr/metrics.jsonl',0),
      ('whisper','Whisper med.','runs/whisper/metrics.jsonl',0),('sv','SenseVoice','logs/sv.log',0)]
D={k:load(p,o) for k,_,p,o in RUNS}; N={k:n for k,n,_,_ in RUNS}
steps=sorted(D['llm2'])
if '--last' in sys.argv: steps=steps[-2:]
for s in steps:
    vals=sorted((D[k][s][2],k) for k in D if s in D[k])
    rk=[k for _,k in vals].index('llm2')+1; x=D['llm2'][s]
    print('PAS %d (prolongement %d) | %s | rang %d/%d | LLM general %.4f religieux %.4f'%(s,s-20000,' | '.join('%s %.4f'%(N[k],c) for c,k in vals),rk,len(vals),x[0],x[1]))
for k,n,_,_ in RUNS:
    if D[k]:
        b=min(D[k].items(),key=lambda kv:kv[1][2]); print('MEILLEUR %s %.4f au pas %d (pas max %d)'%(n,b[1][2],b[0],max(D[k])))
