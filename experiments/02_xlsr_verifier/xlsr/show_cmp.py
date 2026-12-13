# Affiche les comparaisons cles (XLS-R INT8 vs KD, XLS-R INT8 vs XLS-R BF16).
import json, sys
for f in sys.argv[1:]:
    try:
        d = json.load(open(f))
    except Exception as e:
        print(f, 'ABSENT', e); continue
    print('==', f)
    for k in ('A_reglage_actuel', 'choix_sur_reglage'):
        v = d[k]
        print(k, 'kd', v['kd']['test'], 'xlsr', v['xlsr']['test'])
        print('   xlsr_vs_kd', v['xlsr_vs_kd'])
        print('   xlsr_vs_avg70', v['xlsr_vs_avg70'])
    print('xlsr_choix_vs_kd_A_production', d['xlsr_choix_vs_kd_A_production'])
