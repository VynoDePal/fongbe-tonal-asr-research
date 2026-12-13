#!/bin/bash
# Soumission d'essai w2vclean_xsel : w2vclean (passe a taux faible depuis a3h, donnees propres seules, runs/w2vclean/best.pt) INT8
# + KenLM FULLJ_5 (alpha 0.5, beta 0.5, faisceau 32), verification XLS-R INT8 avec la selection choisie pour w2vclean sur les
# 1000 clips de reglage (diag_clean/sel_w2vclean.json). Aucune suppression. Controle INT8, essai 4 clips, frugalite officielle,
# transcription du test seulement si conforme. Soumissions existantes et fichiers proteges verifies a la fin.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
SYS=system_w2vclean_full; VER=system_xlsr_selCL; OUT=sub_w2vclean_xsel
for d in $SYS $VER $OUT; do [ -e $d ] && { echo DEJA_PRESENT $d; exit 1; }; done
ps -eo args | grep -E '^(python|python3) -I|torchrun' | grep -v grep > /dev/null && { echo PROCESSUS_ACTIF; exit 1; }
for f in export_w2v_sc.py infer_w2v_sc.py infer_selx_sc.py run_test_xsel_sc.sh check_sc_int8.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
[ -s runs/w2vclean/best.pt ] && [ -s diag_clean/sel_w2vclean.json ] && [ -s lm/FULLJ_5.bin ] && [ -s lm/FULLJ.unigrams.txt ] || { echo ENTREES_ABSENTES; exit 1; }
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ "$F" -ge 5 ] || { echo DISQUE_INSUFFISANT; exit 1; }
sha256sum runs/w2vclean/best.pt > logs/w2vclean_best_sha256.txt
sha256sum sub_jml_xsel/submission.csv sub_jml_pl_xsel/submission.csv sub_jml_avg30_xsel/submission.csv sub_jml_sc_xsel/submission.csv sub_jml_sc2_xsel/submission.csv sub_jml_avg3h_xsel/submission.csv > logs/wcl_subs6_sha256.txt
echo DEBUT $(date -u +%H:%M:%S)
python -I scripts/export_w2v_sc.py runs/w2vclean/best.pt $SYS lm/FULLJ_5.bin lm/FULLJ.unigrams.txt 0.5 0.5 > logs/export_w2vclean.log 2>&1 || { echo EXPORT_KO; tail -n 20 logs/export_w2vclean.log; exit 1; }
grep -E 'couches|total' logs/export_w2vclean.log | cut -c1-300
grep -q sc_taps $SYS/config.json || { echo CONFIG_SANS_SC; exit 1; }
grep -q sc_syl $SYS/config.json && { echo CONFIG_AVEC_SYL; exit 1; }
sha256sum $SYS/model_int8.pt > $SYS.sha256
CUDA_VISIBLE_DEVICES=0 python -I scripts/check_sc_int8.py runs/w2vclean/best.pt $SYS > logs/check_wcl_int8.log 2>&1 || { echo CONTROLE_INT8_KO; grep -vi warn logs/check_wcl_int8.log | tail -n 15; exit 1; }
grep CONTROLE_INT8 logs/check_wcl_int8.log
mkdir $VER && for f in config.json model_int8.pt vocab.json; do ln system_xlsr_selA/$f $VER/$f; done
python3 -I -c "import json;c=json.load(open('diag_clean/sel_w2vclean.json'))['avg70']['choix_sur_reglage'];g=c['config'];s=dict(margin_max=c['marge_max'],lam=g['lam'],K=16);s.update(dict(mode='beam',a=0.0,b=0.0) if 'beam' in g else dict(a=g['a'],b=g['b']));json.dump(s,open('system_xlsr_selCL/sel.json','w'));print('SEL',s)" || { echo SEL_KO; exit 1; }
du -cbL $SYS $VER | tail -n 1 | awk '{printf "taille_systeme %.1f Mo\n", $1/1e6}'
head -5 val_check.csv > logs/wcl_smoke_in.csv
taskset -c 4 python -I scripts/infer_selx_sc.py --csv logs/wcl_smoke_in.csv --root data --output logs/wcl_smoke_out.csv --weights $SYS --kd $VER --stats logs/wcl_smoke_stats.json > logs/wcl_smoke.log 2>&1 || { echo SMOKE_KO; tail -n 20 logs/wcl_smoke.log; exit 1; }
cat logs/wcl_smoke_stats.json; echo; wc -l logs/wcl_smoke_out.csv
echo FIN_SMOKE $(date -u +%H:%M:%S)
taskset -c 2 python -I official/measure_frugality.py --weights $SYS --weights $VER --command "python -I scripts/infer_selx_sc.py --csv {csv} --root {root} --output {output} --weights $SYS --kd $VER" --csv val_check.csv --root data --report logs/frugal_wcl.json --allow-network > logs/frugal_wcl.log 2>&1 || { echo FRUGAL_KO; tail -n 20 logs/frugal_wcl.log; exit 1; }
grep -v -i -e TypedStorage -e device=storage logs/frugal_wcl.log | tail -n 6
python3 -I -c "import json,sys;v=json.load(open('logs/frugal_wcl.json'))['verdict'];print('VERDICT',v);sys.exit(0 if all(v[k]=='compliant' for k in ('size','RTF','memory')) else 1)" || { echo NON_CONFORME; exit 1; }
echo FRUGAL_OK $(date -u +%H:%M:%S)
bash scripts/run_test_xsel_sc.sh $SYS $VER $OUT 14 > logs/test_w2vclean_xsel.log 2>&1 || { echo TEST_KO; tail -n 20 logs/test_w2vclean_xsel.log; exit 1; }
cat logs/test_w2vclean_xsel.log
for R in sub_jml_avg3h_xsel sub_jml_avg30_xsel; do python3 -I -c "import csv,sys;a={r['id']:r['transcription'] for r in csv.DictReader(open(sys.argv[1]+'/plain.csv',encoding='utf-8'))};b={r['id']:r['transcription'] for r in csv.DictReader(open(sys.argv[2]+'/plain.csv',encoding='utf-8'))};print('differences_vs',sys.argv[1],sum(1 for i in a if a[i]!=b.get(i)),'sur',len(a))" $R $OUT; done
sha256sum -c logs/w2vclean_best_sha256.txt
sha256sum -c logs/wcl_subs6_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
echo FIN_TOUT $(date -u +%H:%M:%S)
