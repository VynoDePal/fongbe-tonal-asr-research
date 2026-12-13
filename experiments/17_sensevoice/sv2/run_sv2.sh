#!/bin/bash
# Prolongement de SenseVoiceSmall (runs/sv, pas 50000) depuis runs/sv/state.pt (modele + optimiseur) : encodeur 1e-5, tetes 1e-4,
# echauffement 300 pas puis decroissance lineaire sur 10 000 pas, nouvel ordre des donnees (graine 20261207), evaluation tous les
# 1000 pas. Relancable (runs/sv2/state.pt). Puis comparaison, log-probabilites GPU et INT8, glouton + KenLM AJ_5 + bootstrap face a a3h,
# et verification dans a3h a la place de XLS-R (meme N-best a3h + AJ_5), bootstrap apparie face a a3h + XLS-R et a3h + SenseVoice.
# Aucune soumission ni aucun systeme existant modifie.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_sv2; OUT=runs/sv2; SVQ=system_svfon2_int8
ps -eo args | grep -E '^(python|torchrun|/opt/conda/bin/python)' | grep -q . && { echo PROCESSUS_ACTIF; exit 1; }
[ -e $OUT ] && [ ! -e $OUT/state.pt ] && { echo DEJA_PRESENT_SANS_ETAT; exit 1; }
for f in train_sv.py patch_train_sv2.py sv_fon.py sv_int8.py sv_enc.py dump_val_sv.py compare_sv2.py greedy_boot.py eval_lm_boot.py sel_avg70_v.py cmp_align.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
[ -s runs/sv/state.pt ] && [ -s runs/sv/best.pt ] && [ -s diag_avgsc/nb_avgsc3h.pkl ] && [ -s diag_avgsc/sel_avgsc3h.pkl ] && [ -s diag_sv/sel_a3h_sv.pkl ] && [ -s lm/val_logprobs_avgsc3h.pkl ] && [ -s lm/val_logprobs_svfon.pkl ] && [ -s lm/val_logprobs_svfon_int8.pkl ] && [ -s lm/val_logprobs_xlsr_ext_int8.pkl ] || { echo ENTREES_ABSENTES; exit 1; }
mkdir -p $O logs
[ -e scripts/train_sv2.py ] || python3 -I scripts/patch_train_sv2.py || { echo PATCH_KO; exit 1; }
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ "$F" -ge 6 ] || [ -e $OUT/state.pt ] || { echo DISQUE_INSUFFISANT; exit 1; }
[ -s $O/inputs_sha256.txt ] || sha256sum runs/sv/state.pt runs/sv/best.pt model/SenseVoiceSmall/model.pt diag_sylh/syl_vocab.json diag_unc/full/sel/train_lam12_m2.csv diag_jmlpl/extra_jml_pl.csv diag_avgsc/nb_avgsc3h.pkl diag_avgsc/sel_avgsc3h.pkl > $O/inputs_sha256.txt
echo DEBUT $(date -u +%H:%M:%S)
COMMON="--max-sec 90 --max-utt 30 --extra-labels diag_unc/full/sel/train_lam12_m2.csv --extra-csv diag_jmlpl/extra_jml_pl.csv --syl-taps 12,35,58 --syl-weight 0.15 --syl-vocab diag_sylh/syl_vocab.json --enc-lr 1e-5 --head-lr 1e-4 --syl-lr 1e-4 --freeze-steps 0 --init-state runs/sv/state.pt --resume --seed 20261207"
if [ ! -e $OUT/state.pt ]; then
  [ -e runs/sv2_dry ] && { echo DRY_DEJA_PRESENT; exit 1; }
  torchrun --standalone --nproc_per_node 2 scripts/train_sv2.py --out runs/sv2_dry --steps 10 --warmup 5 --eval-every 10 --eval-limit 16 --log-every 5 --workers 4 $COMMON > logs/sv2_dry.log 2>&1 || { echo DRY_KO; grep -v -i warn logs/sv2_dry.log | tail -n 30; exit 1; }
  grep -E 'init etat|cles|parametres|pas (1|5|10) |EVAL|ALIGN|FIN' logs/sv2_dry.log | cut -c1-400
  python3 -I -c "import re,sys;t=open('logs/sv2_dry.log').read();m=re.findall(r\"EVAL pas 10 general \{'score': ([0-9.]+)\",t);print('SCORE_DRY',m);sys.exit(0 if 'init etat' in t and m and float(m[0])<0.5 else 1)" || { echo INIT_NON_VERIFIEE; exit 1; }
  rm -rf runs/sv2_dry; echo DRY_OK $(date -u +%H:%M:%S)
fi
torchrun --standalone --nproc_per_node 2 scripts/train_sv2.py --out $OUT --steps 10000 --warmup 300 --eval-every 1000 --log-every 100 --workers 6 --plateau --patience 3 --decay-steps 10000 --min-steps 0 $COMMON >> logs/sv2.log 2>&1 || { echo TRAIN_KO; grep -v -i warn logs/sv2.log | tail -n 30; exit 1; }
grep -E 'EVAL|stagnation|arret|FIN|init etat|reprise' logs/sv2.log | cut -c1-300
echo FIN_TRAIN $(date -u +%H:%M:%S)
python3 -I scripts/compare_sv2.py > logs/sv2_compare.log 2>&1; cat logs/sv2_compare.log
[ -s lm/val_logprobs_svfon2.pkl ] || CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_sv.py gpu $OUT/best.pt lm/val_logprobs_svfon2.pkl > logs/dump_val_svfon2.log 2>&1 || { echo DUMP_KO; tail -n 20 logs/dump_val_svfon2.log; exit 1; }
[ -e $SVQ ] || CUDA_VISIBLE_DEVICES= python -I scripts/dump_val_sv.py export $OUT/best.pt $SVQ > logs/svfon2_export.log 2>&1 || { echo EXPORT_KO; grep -v -i warn logs/svfon2_export.log | tail -n 20; exit 1; }
grep -E 'EXPORT|TAILLE' logs/svfon2_export.log
[ -s lm/val_logprobs_svfon2_int8.pkl ] || CUDA_VISIBLE_DEVICES= taskset -c 0-11 python -I scripts/dump_val_sv.py int8 $SVQ lm/val_logprobs_svfon2_int8.pkl 12 > logs/dump_val_svfon2_int8.log 2>&1 || { echo DUMP_INT8_KO; grep -v -i warn logs/dump_val_svfon2_int8.log | tail -n 20; exit 1; }
echo FIN_DUMP $(date -u +%H:%M:%S)
python3 -I scripts/greedy_boot.py a3h a3h=lm/val_logprobs_avgsc3h.pkl xl=lm/val_logprobs_xlsr_ext_int8.pkl sv=lm/val_logprobs_svfon.pkl sv2=lm/val_logprobs_svfon2.pkl svq=lm/val_logprobs_svfon_int8.pkl svq2=lm/val_logprobs_svfon2_int8.pkl $O/greedy_vs_a3h.json > logs/sv2_greedy.log 2>&1 || { echo GREEDY_KO; tail -n 20 logs/sv2_greedy.log; exit 1; }
grep GLOUTON logs/sv2_greedy.log | cut -c1-900
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models a3h=lm/val_logprobs_avgsc3h.pkl,xl=lm/val_logprobs_xlsr_ext_int8.pkl,svq=lm/val_logprobs_svfon_int8.pkl,svq2=lm/val_logprobs_svfon2_int8.pkl --ref a3h --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --procs 14 --out $O/eval_AJ5_vs_a3h.json > logs/sv2_eval.log 2>&1 || { echo EVAL_KO; tail -n 20 logs/sv2_eval.log; exit 1; }
grep -E '^RES|FIN_EVAL' logs/sv2_eval.log | cut -c1-1500
taskset -c 0-13 python -I scripts/sel_avg70_v.py --nb diag_avgsc/nb_avgsc3h.pkl --lp lm/val_logprobs_svfon2_int8.pkl --rtf-kd 0.10 --out $O/sel_a3h_sv2.json --dump $O/sel_a3h_sv2.pkl --procs 12 > logs/sv2_sel.log 2>&1 || { echo SEL_KO; tail -n 20 logs/sv2_sel.log; exit 1; }
grep -E '^TAB|^CHOIX|^HASARD|^SYSTEMES' logs/sv2_sel.log | cut -c1-1200
python -I scripts/cmp_align.py diag_avgsc/sel_avgsc3h.pkl $O/sel_a3h_sv2.pkl $O/cmp_a3h_sv2-vs-a3h_xlsr.json > logs/sv2_cmp.log 2>&1
echo CMP a3h+SV2 vs a3h+XLS-R; grep RESUME logs/sv2_cmp.log | cut -c1-3000
python -I scripts/cmp_align.py diag_sv/sel_a3h_sv.pkl $O/sel_a3h_sv2.pkl $O/cmp_a3h_sv2-vs-a3h_sv.json > logs/sv2_cmp_sv.log 2>&1
echo CMP a3h+SV2 vs a3h+SV; grep RESUME logs/sv2_cmp_sv.log | cut -c1-3000
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)
