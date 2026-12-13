import csv, subprocess, os, sys, math
sys.path.insert(0,'/workspace/zindi/official')
from score import tokens, _distance
S='/workspace/zindi'; W=S+'/zcheck_'+os.path.basename(sys.argv[1]); os.makedirs(W,exist_ok=True)
rows=list(csv.DictReader(open(S+'/val_check.csv',encoding='utf-8')))
rel_ids={r['id'] for r in csv.DictReader(open(S+'/data/Train_religious.csv',encoding='utf-8-sig'))}
N=14
for j in range(N):
    w=csv.writer(open(f'{W}/in_{j}.csv','w',newline='',encoding='utf-8')); w.writerow(['id','audio_path'])
    for r in rows[j::N]: w.writerow([r['id'],r['audio_path']])
ps=[subprocess.Popen(['taskset','-c',str(j),'python','-I',S+'/scripts/infer.py','--csv',f'{W}/in_{j}.csv','--root',S+'/data','--output',f'{W}/out_{j}.csv','--weights',sys.argv[1]],stdout=subprocess.DEVNULL,stderr=open(f'{W}/log_{j}.txt','w')) for j in range(N)]
for p in ps: p.wait()
hyp={}
for j in range(N):
    for r in csv.DictReader(open(f'{W}/out_{j}.csv',encoding='utf-8')): hyp[r['id']]=r['transcription']
acc={}
for r in rows:
    g='religieux' if r['id'] in rel_ids else 'general'
    ref=tokens(r['transcription'],False); h=tokens(hyp.get(r['id'],''),False)
    if not ref: continue
    E=_distance(ref,h); L=len(ref); a=acc.setdefault(g,[0.0,0.0,0.0,0,0,0])
    a[0]+=math.sqrt(L)*E/L; a[1]+=math.sqrt(L)*E; a[2]+=math.sqrt(L); a[3]+=E; a[4]+=L; a[5]+=1
for g,a in acc.items():
    print(g,'n',a[5],'syll/utt %.1f'%(a[4]/a[5]),'| taux pondere (score.py) %.4f'%(a[0]/a[2]),'| editions ponderees (guide Zindi) %.4f'%(a[1]/a[2]),'| global %.4f'%(a[3]/a[4]))
g,r=acc['general'],acc['religieux']; fg=6382/g[5]; fr=3025/r[5]
print('estimation test (68%% general / 32%% religieux), formule guide Zindi: %.3f'%((g[1]*fg+r[1]*fr)/(g[2]*fg+r[2]*fr)))
print('FIN')

