# Bootstrap apparie : avg70 + verificateur XLS-R contre avg70 + verificateur KD, memes clips de test (2590), memes tirages.
import pickle, sys, json
import numpy as np
K = pickle.load(open(sys.argv[1], 'rb')); X = pickle.load(open(sys.argv[2], 'rb'))
assert K['ids'] == X['ids']
EVAL = K['EVAL']; TUNE = K['TUNE']; GEN = K['GEN']; W = K['W']
def comp(e, sel):
    g = sel & GEN; r = sel & ~GEN
    a = (W[g]*e[g]).sum()/W[g].sum(); b = (W[r]*e[r]).sum()/W[r].sum()
    return dict(general=round(float(a),5), religieux=round(float(b),5), composite=round(float(a+0.5*b),5))
rng = np.random.default_rng(20261130)
IG = np.where(EVAL & GEN)[0]; IR = np.where(EVAL & ~GEN)[0]
BG = IG[rng.integers(0, len(IG), (1000, len(IG)))]; BR = IR[rng.integers(0, len(IR), (1000, len(IR)))]
def bc(e): return (W[BG]*e[BG]).sum(1)/W[BG].sum(1) + 0.5*(W[BR]*e[BR]).sum(1)/W[BR].sum(1)
def boot(e1, e0):
    d = bc(e1) - bc(e0)
    return dict(delta=round(float(comp(e1,EVAL)['composite']-comp(e0,EVAL)['composite']),5), ic95=[round(float(np.percentile(d,2.5)),5), round(float(np.percentile(d,97.5)),5)], p_aucun_gain=round(float((d>=0).mean()),4),
                ameliores_pct=round(100*float((e1<e0-1e-12)[EVAL].mean()),1), degrades_pct=round(100*float((e1>e0+1e-12)[EVAL].mean()),1))
out = {}
out['avg70_seul'] = dict(reglage=comp(K['eprod'],TUNE), test=comp(K['eprod'],EVAL))
for nm, kk in (('A_reglage_actuel', 'A_e'), ('choix_sur_reglage', 'best_e')):
    out[nm] = dict(kd=dict(reglage=comp(K[kk],TUNE), test=comp(K[kk],EVAL)), xlsr=dict(reglage=comp(X[kk],TUNE), test=comp(X[kk],EVAL)), xlsr_vs_kd=boot(X[kk],K[kk]), xlsr_vs_avg70=boot(X[kk],K['eprod']), kd_vs_avg70=boot(K[kk],K['eprod']))
out['xlsr_choix_vs_kd_A_production'] = boot(X['best_e'], K['A_e'])
out['xlsr_A_vs_kd_A_production'] = boot(X['A_e'], K['A_e'])
for q in sorted(X['C_e']):
    out['meme_part_'+q] = dict(xlsr_vs_kd=boot(X['C_e'][q], K['C_e'][q]), xlsr_test=comp(X['C_e'][q],EVAL)['composite'], kd_test=comp(K['C_e'][q],EVAL)['composite'])
print(json.dumps(out, ensure_ascii=False, indent=1))
json.dump(out, open(sys.argv[3], 'w'), indent=1, ensure_ascii=False)
