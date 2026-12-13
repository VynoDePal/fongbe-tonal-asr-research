#!/bin/bash
# Reprise de XLS-R prolonge (runs/xlsr_ext/best.pt, pas 33000, lu sans modification) avec fiable + Bible + clips JML,
# 6000 pas max (taux 1e-5 / 3e-5, plateau). Export INT8 + log-probabilites CPU, comparaison comme verificateur sur le
# N-best de w2vjml prolonge (KenLM A+JML), frugalite, transcription du test -> sub_jml_xsel2.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
for d in runs/xlsrjml runs/xdry system_xlsrjml_sel system_xlsrjml_selA sub_jml_xsel2; do [ -e $d ] && { echo DEJA_PRESENT $d; exit 1; }; done
pgrep -f python > /dev/null && { echo PROCESSUS_ACTIF; exit 1; }
sha256sum runs/xlsr_ext/best.pt runs/w2vjml_ext/best.pt diag_jml/nb_jmlx_AJ.pkl diag_jml/sel_jmlx_AJ.pkl system_w2vjml_full/model_int8.pt > diag_jml/xjml_inputs_sha.txt
python -I scripts/patch_xlsr_jml.py || { echo PATCH_KO; exit 1; }
python -I -m py_compile scripts/train_xlsr_jml.py || { echo COMPILE_KO; exit 1; }
COMMON='--init runs/xlsr_ext/best.pt --step-offset 33000 --freeze-steps 0 --mask-prob 0.25 --mask-feat 0.05 --layerdrop 0.0 --extra-csv diag_jml/jml_extra.csv --seed 20261202'
torchrun --standalone --nproc_per_node 2 scripts/train_xlsr_jml.py --out runs/xdry --steps 10 --warmup 5 --eval-every 10 --eval-limit 16 --log-every 5 --workers 4 --enc-lr 1e-5 --head-lr 3e-5 $COMMON > logs/xdry.log 2>&1 || { echo DRY_KO; tail -n 30 logs/xdry.log; exit 1; }
grep -E 'clips externes|train |init|EVAL|FIN' logs/xdry.log | cut -c1-400
rm -r runs/xdry
echo DRY_OK
torchrun --standalone --nproc_per_node 2 scripts/train_xlsr_jml.py --out runs/xlsrjml --steps 6000 --enc-lr 1e-5 --head-lr 3e-5 --warmup 300 --eval-every 1000 --log-every 100 --workers 6 --plateau --patience 2 --decay-steps 3000 --min-steps 2000 $COMMON > logs/xlsrjml.log 2>&1 || { echo TRAIN_KO; tail -n 30 logs/xlsrjml.log; exit 1; }
grep -E 'EVAL|stagnation|arret|FIN' logs/xlsrjml.log | cut -c1-400
echo FIN_TRAIN
for essai in 1 2 3; do
  if [ $essai = 1 ]; then SK=''; else SK='--skip-export'; fi
  taskset -c 0-13 python -I scripts/dump_val_xlsr_int8.py --ckpt runs/xlsrjml/best.pt --sysdir system_xlsrjml_sel --out lm/val_logprobs_xlsrjml_int8.pkl --procs 8 $SK >> logs/xlsrjml_int8_dump.log 2>&1 && break
  echo REPRISE_$essai
done
[ -f lm/val_logprobs_xlsrjml_int8.pkl ] || { echo DUMP_KO; tail -n 20 logs/xlsrjml_int8_dump.log; exit 1; }
grep -E 'EXPORT|FIN_XINT8' logs/xlsrjml_int8_dump.log
RTF=$(python -I -c "import json;l=[x for x in open('logs/xlsrjml_int8_dump.log') if x.startswith('FIN_XINT8')][-1];print(json.loads(l.split(' ',1)[1])['rtf_modele_1thread'])")
echo RTF_XLSRJML=$RTF
taskset -c 0-13 python -I scripts/sel_avg70_v.py --nb diag_jml/nb_jmlx_AJ.pkl --lp lm/val_logprobs_xlsrjml_int8.pkl --rtf-kd $RTF --out diag_jml/sel_jmlx_AJ_xjml.json --dump diag_jml/sel_jmlx_AJ_xjml.pkl --procs 12 > logs/sel_jmlx_AJ_xjml.log 2>&1 || { echo SEL_KO; tail -n 20 logs/sel_jmlx_AJ_xjml.log; exit 1; }
python -I scripts/cmp_align.py diag_jml/sel_jmlx_AJ.pkl diag_jml/sel_jmlx_AJ_xjml.pkl diag_jml/cmp_xjml_vs_xlsr.json > logs/cmp_xjml_vs_xlsr.log 2>&1
grep RESUME logs/cmp_xjml_vs_xlsr.log | cut -c1-3500
python -I scripts/cmp_align.py diag_unc/selv_xlsr8.pkl diag_jml/sel_jmlx_AJ_xjml.pkl diag_jml/cmp_xjml_vs_sysA.json > logs/cmp_xjml_vs_sysA.log 2>&1
grep RESUME logs/cmp_xjml_vs_sysA.log | cut -c1-3500
python -I scripts/gate_xjml.py diag_jml/cmp_xjml_vs_xlsr.json || { echo NOUVEAU_VERIFICATEUR_NETTEMENT_MOINS_BON; exit 1; }
mkdir -p system_xlsrjml_selA
for f in model_int8.pt config.json vocab.json; do ln system_xlsrjml_sel/$f system_xlsrjml_selA/$f; done
cp system_xlsr_selA/sel.json system_xlsrjml_selA/sel.json
SYS=system_w2vjml_full; VER=system_xlsrjml_selA
head -5 val_check.csv > logs/jx2_smoke_in.csv
taskset -c 4 python -I scripts/infer_selx.py --csv logs/jx2_smoke_in.csv --root data --output logs/jx2_smoke_out.csv --weights $SYS --kd $VER --stats logs/jx2_smoke_stats.json > logs/jx2_smoke.log 2>&1 || { echo SMOKE_KO; tail -n 20 logs/jx2_smoke.log; exit 1; }
echo FIN_SMOKE
taskset -c 2 python -I official/measure_frugality.py --weights $SYS --weights $VER --command "python -I scripts/infer_selx.py --csv {csv} --root {root} --output {output} --weights $SYS --kd $VER" --csv val_check.csv --root data --report logs/frugal_jx2.json --allow-network > logs/frugal_jx2.log 2>&1 || { echo FRUGAL_KO; tail -n 20 logs/frugal_jx2.log; exit 1; }
grep -v -i -e TypedStorage -e device=storage logs/frugal_jx2.log | tail -n 6
python3 -I -c "import json,sys;v=json.load(open('logs/frugal_jx2.json'))['verdict'];print('VERDICT',v);sys.exit(0 if all(v[k]=='compliant' for k in ('size','RTF','memory')) else 1)" || { echo NON_CONFORME; exit 1; }
echo FRUGAL_OK
bash scripts/run_test_xsel.sh $SYS $VER sub_jml_xsel2 14 > logs/test_jml_xsel2.log 2>&1 || { echo TEST_KO; tail -n 20 logs/test_jml_xsel2.log; exit 1; }
cat logs/test_jml_xsel2.log
sha256sum -c diag_jml/xjml_inputs_sha.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT
