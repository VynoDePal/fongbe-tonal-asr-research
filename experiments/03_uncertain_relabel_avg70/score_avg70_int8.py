# Comparaison sur la validation : production INT8 (system_w2v, diag_ens/prod_val) contre avg70 INT8 (system_w2vavg70),
# meme decodage (decode(), KenLM A_5, alpha 0.5, beta 0.5, faisceau 32). Bootstrap apparie, test = 2590 clips hors nb_1000.
import csv,sys,math,json,pickle,glob
import numpy as np
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import tokens,_distance
ref={r['id']:(r['transcription'],r['group']) for r in csv.DictReader(open(S+'/diag_ens/val_all.csv',encoding='utf-8'))}
TID={x['id'] for x in pickle.load(open(S+'/diag_wnb/nb_1000.pkl','rb'))['items']}
def load(fs):
    d={}
    for f in fs:
        for r in csv.DictReader(open(f,encoding='utf-8')): d[r['id']]=r['transcription']
    return d
P=load(glob.glob(S+'/diag_ens/prod_val/out_*.csv')); Q=load(glob.glob(S+'/diag_unc/avg70_int8/shards/out_*.csv'))
ids=[i for i in ref if tokens(ref[i][0],False)]
miss=[i for i in ids if i not in P or i not in Q]; assert not miss, ('manquants',len(miss))
G=np.array([ref[i][1]=='general' for i in ids]); T=np.array([i in TID for i in ids]); W=np.array([math.sqrt(len(tokens(ref[i][0],False))) for i in ids])
def err(H): return np.array([_distance(tokens(ref[i][0],False),tokens(H[i],False))/len(tokens(ref[i][0],False)) for i in ids])
ep,eq=err(P),err(Q)
rng=np.random.default_rng(20261130); res={}
for nm,m in (('test_2590',~T),('reglage_1000',T),('tous_3590',np.ones(len(ids),bool))):
    IG=np.where(m&G)[0]; IR=np.where(m&~G)[0]
    BG=IG[rng.integers(0,len(IG),(1000,len(IG)))]; BR=IR[rng.integers(0,len(IR),(1000,len(IR)))]
    bc=lambda e:(W[BG]*e[BG]).sum(1)/W[BG].sum(1)+0.5*(W[BR]*e[BR]).sum(1)/W[BR].sum(1)
    def cp(e):
        g=m&G; r=m&~G; a=float((W[g]*e[g]).sum()/W[g].sum()); b=float((W[r]*e[r]).sum()/W[r].sum()); return dict(general=round(a,5),religieux=round(b,5),composite=round(a+0.5*b,5))
    d=bc(eq)-bc(ep); cP=cp(ep); cQ=cp(eq)
    res[nm]=dict(production_w2v_int8=cP,avg70_int8=cQ,delta=round(cQ['composite']-cP['composite'],5),ic95=[round(float(np.percentile(d,2.5)),5),round(float(np.percentile(d,97.5)),5)],p_aucun_gain=round(float((d>=0).mean()),4),ameliores_pct=round(100*float((eq<ep-1e-12)[m].mean()),1),degrades_pct=round(100*float((eq>ep+1e-12)[m].mean()),1))
    print(nm,json.dumps(res[nm],ensure_ascii=False),flush=True)
json.dump(res,open(S+'/diag_unc/eval_avg70_int8.json','w'),indent=1,ensure_ascii=False)
print('FIN_SCORE',flush=True)
