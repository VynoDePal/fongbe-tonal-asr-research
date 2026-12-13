#!/bin/bash
# Systeme jml_sc2_xsel : w2vsc2 (prolongement de w2vsc, runs/w2vsc2/best.pt, pas 34000 au total) INT8
# + KenLM FULLJ_5 (alpha 0.5, beta 0.5, faisceau 32), verification XLS-R INT8 avec la selection choisie pour w2vsc2
# sur les 1000 clips de reglage (diag_w2vsc2/sel_sc2_AJ.json). Controle INT8, essai 4 clips, frugalite officielle, test si conforme.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
SYS=system_w2vsc2_full; VER=system_xlsr_selSC2; OUT=sub_jml_sc2_xsel
for d in $SYS $VER $OUT; do [ -e $d ] && { echo DEJA_PRESENT $d; exit 1; }; done
pgrep -f 'python -I' > /dev/null && { echo PROCESSUS_ACTIF; exit 1; }
for f in export_w2v_sc.py infer_w2v_sc.py infer_selx_sc.py run_test_xsel_sc.sh check_sc_int8.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
sha256sum runs/w2vsc2/best.pt > logs/w2vsc2_best_sha256.txt
sha256sum sub_jml_xsel/submission.csv sub_jml_pl_xsel/submission.csv sub_jml_avg30_xsel/submission.csv sub_jml_sc_xsel/submission.csv > logs/jml_subs4_sha256.txt
python -I scripts/export_w2v_sc.py runs/w2vsc2/best.pt $SYS lm/FULLJ_5.bin lm/FULLJ.unigrams.txt 0.5 0.5 > logs/export_w2vsc2.log 2>&1 || { echo EXPORT_KO; tail -n 20 logs/export_w2vsc2.log; exit 1; }
grep -E 'pas|couches|total' logs/export_w2vsc2.log | cut -c1-300
grep -q sc_taps $SYS/config.json || { echo CONFIG_SANS_SC; exit 1; }
sha256sum $SYS/model_int8.pt > $SYS.sha256
CUDA_VISIBLE_DEVICES=0 python -I scripts/check_sc_int8.py runs/w2vsc2/best.pt $SYS > logs/check_sc2_int8.log 2>&1 || { echo CONTROLE_INT8_KO; grep -vi warn logs/check_sc2_int8.log | tail -n 15; exit 1; }
grep CONTROLE_INT8 logs/check_sc2_int8.log
mkdir $VER && for f in config.json model_int8.pt vocab.json; do ln system_xlsr_selA/$f $VER/$f; done
python3 -I -c "import json;c=json.load(open('diag_w2vsc2/sel_sc2_AJ.json'))['avg70']['choix_sur_reglage'];g=c['config'];s=dict(margin_max=c['marge_max'],lam=g['lam'],K=16);s.update(dict(mode='beam',a=0.0,b=0.0) if 'beam' in g else dict(a=g['a'],b=g['b']));json.dump(s,open('system_xlsr_selSC2/sel.json','w'));print('SEL',s)" || { echo SEL_KO; exit 1; }
du -cbL $SYS $VER | tail -n 1 | awk '{printf "taille_systeme %.1f Mo\n", $1/1e6}'
head -5 val_check.csv > logs/jsc2x_smoke_in.csv
taskset -c 4 python -I scripts/infer_selx_sc.py --csv logs/jsc2x_smoke_in.csv --root data --output logs/jsc2x_smoke_out.csv --weights $SYS --kd $VER --stats logs/jsc2x_smoke_stats.json > logs/jsc2x_smoke.log 2>&1 || { echo SMOKE_KO; tail -n 20 logs/jsc2x_smoke.log; exit 1; }
cat logs/jsc2x_smoke_stats.json; echo; wc -l logs/jsc2x_smoke_out.csv
echo FIN_SMOKE $(date -u +%H:%M:%S)
taskset -c 2 python -I official/measure_frugality.py --weights $SYS --weights $VER --command "python -I scripts/infer_selx_sc.py --csv {csv} --root {root} --output {output} --weights $SYS --kd $VER" --csv val_check.csv --root data --report logs/frugal_jsc2x.json --allow-network > logs/frugal_jsc2x.log 2>&1 || { echo FRUGAL_KO; tail -n 20 logs/frugal_jsc2x.log; exit 1; }
grep -v -i -e TypedStorage -e device=storage logs/frugal_jsc2x.log | tail -n 6
python3 -I -c "import json,sys;v=json.load(open('logs/frugal_jsc2x.json'))['verdict'];print('VERDICT',v);sys.exit(0 if all(v[k]=='compliant' for k in ('size','RTF','memory')) else 1)" || { echo NON_CONFORME; exit 1; }
echo FRUGAL_OK $(date -u +%H:%M:%S)
bash scripts/run_test_xsel_sc.sh $SYS $VER $OUT 14 > logs/test_jml_sc2_xsel.log 2>&1 || { echo TEST_KO; tail -n 20 logs/test_jml_sc2_xsel.log; exit 1; }
cat logs/test_jml_sc2_xsel.log
for R in sub_jml_sc_xsel sub_jml_avg30_xsel; do python3 -I -c "import csv,sys;a={r['id']:r['transcription'] for r in csv.DictReader(open(sys.argv[1]+'/plain.csv',encoding='utf-8'))};b={r['id']:r['transcription'] for r in csv.DictReader(open(sys.argv[2]+'/plain.csv',encoding='utf-8'))};print('differences_vs',sys.argv[1],sum(1 for i in a if a[i]!=b.get(i)),'sur',len(a))" $R $OUT; done
sha256sum -c logs/w2vsc2_best_sha256.txt
sha256sum -c logs/jml_subs4_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT $(date -u +%H:%M:%S)
