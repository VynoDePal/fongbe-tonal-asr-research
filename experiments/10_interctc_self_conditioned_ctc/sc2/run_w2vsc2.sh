#!/bin/bash
# Prolongement de w2vsc (InterCTC + SC-CTC) depuis runs/w2vsc/state.pt (pas 28000, modele + optimiseur) : taux bas,
# nouvel ordre des donnees, 6000 pas au plus avec decroissance sur plateau (patience 2). Puis log-probabilites de validation,
# KenLM AJ_5 + bootstrap (reference w2vsc), N-best + verification XLS-R + bootstrap apparie contre w2vsc. Sources en lecture seule.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_w2vsc2; OUT=runs/w2vsc2
[ -e $OUT ] && { echo DEJA_PRESENT; exit 1; }
pgrep -f train_w2vbert > /dev/null && { echo ENTRAINEMENT_ACTIF; exit 1; }
pgrep -f 'python -I scripts' > /dev/null && { echo PROCESSUS_ACTIF; exit 1; }
mkdir -p $O
[ -e scripts/train_w2vbert_sc2.py ] || python3 -I scripts/patch_train_sc2.py || { echo PATCH_KO; exit 1; }
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ "$F" -ge 12 ] || { echo DISQUE_INSUFFISANT; exit 1; }
sha256sum runs/w2vsc/best.pt runs/w2vsc/state.pt > $O/inputs_sha256.txt
echo DEBUT $(date -u +%H:%M:%S)
COMMON="--max-sec 90 --ckpt-layers --freeze-steps 0 --enc-lr 1e-5 --head-lr 3e-5 --extra-labels diag_unc/full/sel/train_lam12_m2.csv --extra-csv diag_jmlpl/extra_jml_pl.csv --sc-taps 8,12,16,20 --sc-weight 0.3 --sc-cond 1 --init-state runs/w2vsc/state.pt --resume --seed 20261205"
torchrun --standalone --nproc_per_node 2 scripts/train_w2vbert_sc2.py --out runs/w2vsc2_dry --steps 10 --warmup 5 --eval-every 10 --eval-limit 16 --log-every 5 --workers 4 $COMMON > logs/w2vsc2_dry.log 2>&1 || { echo DRY_KO; tail -n 30 logs/w2vsc2_dry.log; exit 1; }
grep -E 'init etat|sc_taps|train |pas (1|5|10) |EVAL|FIN' logs/w2vsc2_dry.log | cut -c1-300
python3 -I -c "import re,sys;t=open('logs/w2vsc2_dry.log').read();m=re.findall(r\"EVAL pas 10 general \{'score': ([0-9.]+)\",t);print('SCORE_DRY',m);sys.exit(0 if 'init etat' in t and m and float(m[0])<0.4 else 1)" || { echo INIT_NON_VERIFIEE; exit 1; }
rm -rf runs/w2vsc2_dry; echo DRY_OK $(date -u +%H:%M:%S)
torchrun --standalone --nproc_per_node 2 scripts/train_w2vbert_sc2.py --out $OUT --steps 6000 --warmup 300 --eval-every 1000 --log-every 100 --workers 6 --plateau --patience 2 --decay-steps 3000 --min-steps 2000 $COMMON >> logs/w2vsc2.log 2>&1 || { echo TRAIN_KO; tail -n 30 logs/w2vsc2.log; exit 1; }
grep -E 'EVAL|stagnation|arret|FIN|init etat|reprise' logs/w2vsc2.log | cut -c1-300
echo FIN_TRAIN $(date -u +%H:%M:%S)
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_logprobs_sc.py $OUT/best.pt lm/val_logprobs_w2vsc2.pkl > logs/dump_val_w2vsc2.log 2>&1 || { echo DUMP_KO; tail -n 20 logs/dump_val_w2vsc2.log; exit 1; }
echo FIN_DUMP $(date -u +%H:%M:%S)
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models sc=lm/val_logprobs_w2vsc.pkl,sc2=lm/val_logprobs_w2vsc2.pkl,a30=lm/val_logprobs_plavg30.pkl --ref sc --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --procs 14 --out $O/eval_AJ5_vs_sc.json > logs/w2vsc2_eval.log 2>&1 || { echo EVAL_KO; tail -n 20 logs/w2vsc2_eval.log; exit 1; }
grep -E '^RES|FIN_EVAL' logs/w2vsc2_eval.log | cut -c1-1500
taskset -c 0-13 python -I scripts/wnb_prepare.py --pkl lm/val_logprobs_w2vsc2.pkl --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --all --beams 32 --K 16 --procs 14 --out $O/nb_sc2_AJ.pkl > logs/w2vsc2_nb_val.log 2>&1 || { echo NB_KO; exit 1; }
taskset -c 0-13 python -I scripts/sel_avg70_v.py --nb $O/nb_sc2_AJ.pkl --lp lm/val_logprobs_xlsr_ext_int8.pkl --rtf-kd 0.4615 --out $O/sel_sc2_AJ.json --dump $O/sel_sc2_AJ.pkl --procs 12 > logs/w2vsc2_sel_val.log 2>&1 || { echo SEL_KO; exit 1; }
grep CHOIX logs/w2vsc2_sel_val.log | head -n 1 | cut -c1-1200
python -I scripts/cmp_align.py diag_w2vsc/sel_sc_AJ.pkl $O/sel_sc2_AJ.pkl $O/cmp_sc2_vs_sc.json > logs/w2vsc2_cmp.log 2>&1
echo CMP sc2 vs sc; grep RESUME logs/w2vsc2_cmp.log | cut -c1-3000
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT $(date -u +%H:%M:%S)
