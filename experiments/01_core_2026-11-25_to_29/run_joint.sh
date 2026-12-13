#!/bin/bash
cd /workspace/zindi
export PYTHONUNBUFFERED=1
mkdir -p diag_joint
for d in runs/joint_A runs/joint_B runs/joint_C; do [ -e $d ] && { echo DEJA_PRESENT $d; exit 1; }; done
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_AVANT_VERIFIE
sha256sum runs/w2v/best.pt runs/aed_B/ckpt_1500.pt diag_wnb/nb_all.pkl > diag_joint/inputs_sha.txt
post1 () {
  T=$1; DA=$2; DB=$3; ST=$4; G=$5; CP=$6
  taskset -c $CP python -I scripts/wnb_prepare.py --pkl $DA/val_lp.pkl --all --procs 8 --out diag_joint/nb_"$T"_A.pkl > logs/joint_"$T"_nbA.log 2>&1 || { echo NB_A_KO; tail -n 20 logs/joint_"$T"_nbA.log; return 1; }
  taskset -c $CP python -I scripts/wnb_prepare.py --pkl $DB/val_lp.pkl --all --procs 8 --out diag_joint/nb_"$T"_B.pkl > logs/joint_"$T"_nbB.log 2>&1 || { echo NB_B_KO; tail -n 20 logs/joint_"$T"_nbB.log; return 1; }
  python -I scripts/nb_subset.py --nb diag_wnb/nb_all.pkl --lp $DB/val_lp.pkl --out diag_joint/nb_"$T"_P.pkl || return 1
  CUDA_VISIBLE_DEVICES=$G taskset -c $CP python -I scripts/score_aed.py --nb diag_joint/nb_"$T"_B.pkl --mem diag_joint/mem_"$T"_B.npy --out diag_joint/sc_"$T"_Bown.pkl --enc $DB/ckpt_$ST.pt --lpref $DB/val_lp.pkl --ckpt J=$DB/dec_$ST.pt > logs/joint_"$T"_scB.log 2>&1 || { echo SC_B_KO; tail -n 20 logs/joint_"$T"_scB.log; return 1; }
  CUDA_VISIBLE_DEVICES=$G taskset -c $CP python -I scripts/score_aed.py --nb diag_joint/nb_"$T"_P.pkl --mem diag_joint/mem_"$T"_PB.npy --out diag_joint/sc_"$T"_PB.pkl --enc $DB/ckpt_$ST.pt --lpref $DB/val_lp.pkl --ckpt J=$DB/dec_$ST.pt > logs/joint_"$T"_scPB.log 2>&1 || { echo SC_PB_KO; tail -n 20 logs/joint_"$T"_scPB.log; return 1; }
  grep -h FIN_SCORE logs/joint_"$T"_scB.log logs/joint_"$T"_scPB.log | cut -c1-300
}
post2 () {
  T=$1; DC=$2; ST=$3; G=$4; CP=$5
  CUDA_VISIBLE_DEVICES=$G taskset -c $CP python -I scripts/score_aed.py --nb diag_joint/nb_"$T"_P.pkl --mem diag_joint/mem_"$T"_PC.npy --out diag_joint/sc_"$T"_PC.pkl --ckpt C=$DC/dec_$ST.pt --ckpt O=runs/aed_B/ckpt_1500.pt > logs/joint_"$T"_scPC.log 2>&1 || { echo SC_PC_KO; tail -n 20 logs/joint_"$T"_scPC.log; return 1; }
  grep -h FIN_SCORE logs/joint_"$T"_scPC.log | cut -c1-300
}
ana () {
  T=$1; DA=$2; DB=$3; DC=$4; BOOT=$5
  taskset -c 0-13 python -I scripts/analyze_joint.py --nbP diag_joint/nb_"$T"_P.pkl --nbA diag_joint/nb_"$T"_A.pkl --nbB diag_joint/nb_"$T"_B.pkl --lpA $DA/val_lp.pkl --lpB $DB/val_lp.pkl --scBown diag_joint/sc_"$T"_Bown.pkl --scPB diag_joint/sc_"$T"_PB.pkl --scPC diag_joint/sc_"$T"_PC.pkl --runs $DA,$DB,$DC --boot $BOOT --out diag_joint/joint_"$T".json > logs/joint_"$T"_analyse.log 2>&1 || { echo ANA_KO; tail -n 30 logs/joint_"$T"_analyse.log; return 1; }
  grep -e FIN_ANALYSE logs/joint_"$T"_analyse.log
}
# ---------- essai de bout en bout (20 pas) ----------
rm -rf runs/jdry_A runs/jdry_B runs/jdry_C
DRY='--steps 20 --warmup 10 --eval-steps 0,20 --ckpt-steps 20 --log-every 5 --gstat-every 5 --eval-limit 48 --dump-limit 40'
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7 python -I scripts/train_joint.py --mode A --out runs/jdry_A $DRY --dump > logs/jdry_A.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 taskset -c 8-15 python -I scripts/train_joint.py --mode B --out runs/jdry_B $DRY --dump > logs/jdry_B.log 2>&1 &
P2=$!
wait $P1; R1=$?; wait $P2; R2=$?
[ $R1 = 0 ] && [ $R2 = 0 ] || { echo DRY_TRAIN_KO $R1 $R2; tail -n 25 logs/jdry_A.log logs/jdry_B.log; exit 1; }
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7 python -I scripts/train_joint.py --mode C --out runs/jdry_C $DRY > logs/jdry_C.log 2>&1 || { echo DRY_C_KO; tail -n 25 logs/jdry_C.log; exit 1; }
grep -h -e 'controle gel' -e FIN_DUMP -e 'EVAL pas 20' logs/jdry_A.log logs/jdry_B.log logs/jdry_C.log | cut -c1-300
post1 dry runs/jdry_A runs/jdry_B 20 1 8-15 || exit 1
post2 dry runs/jdry_C 20 0 0-7 || exit 1
ana dry runs/jdry_A runs/jdry_B runs/jdry_C 100 || exit 1
rm -f runs/jdry_A/ckpt_20.pt runs/jdry_B/ckpt_20.pt diag_joint/mem_dry_*.npy
echo ESSAI_BOUT_EN_BOUT_OK
# ---------- smoke test 500 pas ----------
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7 python -I scripts/train_joint.py --mode A --out runs/joint_A --dump > logs/joint_A.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 taskset -c 8-15 python -I scripts/train_joint.py --mode B --out runs/joint_B --dump > logs/joint_B.log 2>&1 &
P2=$!
wait $P1; R1=$?; wait $P2; R2=$?
echo FIN_TRAIN_AB $R1 $R2
[ $R1 = 0 ] && [ $R2 = 0 ] || { tail -n 25 logs/joint_A.log logs/joint_B.log; exit 1; }
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7 python -I scripts/train_joint.py --mode C --out runs/joint_C > logs/joint_C.log 2>&1 &
P3=$!
post1 s500 runs/joint_A runs/joint_B 500 1 8-15 || exit 1
wait $P3; R3=$?
echo FIN_TRAIN_C $R3
[ $R3 = 0 ] || { tail -n 25 logs/joint_C.log; exit 1; }
post2 s500 runs/joint_C 500 0 0-7 || exit 1
ana s500 runs/joint_A runs/joint_B runs/joint_C 1000 || exit 1
echo FIN_ANALYSE
sha256sum -c diag_joint/inputs_sha.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT
