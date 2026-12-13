#!/bin/bash
# FonW2V Stage 3 : strategie A sur 5 000 pas (min_lr_ratio 0,1) depuis omniASR_W2V_300M, puis evaluation des pas 3 000 et 5 000
# face au modele d'origine : sondes tonales (memes segments que eval_s1000) et fine-tuning CTC court (graine 1 pour les deux pas,
# graine 2 pour l'origine et le meilleur pas). Supprime d'abord les representations de la sonde du pas 1 000 (demande utilisateur).
set -u
C=/workspace/fonw2v/code_r5
cd $C || exit 1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
SYSPY=python3
TRS=torchrun
VPY=/workspace/omni-venv/bin/python
VTR=/workspace/omni-venv/bin/torchrun
W=/workspace/fonw2v
R=$W/runs
O=$R/stage3
OLD=$W/eval_s1000
E=$W/eval_s3k5k
ORIG=/workspace/fonw2v_audit/ckpt/omniASR-W2V-300M.pt
OSHA=1954d9c45f9f0b8ab15956601f5acac8f85f3c21c32f811a40993b82e5a4c5b0
S3=$O/ckpt_step003000/state.pt
S5=$O/ckpt_step005000/state.pt
echo DEBUT $(date -u +%H:%M:%S)
ps -eo args | grep -E 'torchrun|train_ssl|train_ctc|infer_selx|extract_omni' | grep -v grep && { echo GPU_OCCUPE; exit 1; }
for f in $OLD/tone/f_*.npy; do [ -e "$f" ] || continue; s=$(du -sh "$f" | cut -f1); rm -f -- "$f"; echo SUPPRIME $s $f; done
du -sh $OLD; df -h /workspace | tail -n 1
$VPY -I -m unittest discover -s tests -t . > $W/tests_r5.log 2>&1 || { echo TESTS_KO; tail -n 20 $W/tests_r5.log; exit 1; }
tail -n 1 $W/tests_r5.log
if [ ! -e $O/done ]; then
  [ -e $O ] && { echo SORTIE_PARTIELLE $O; exit 1; }
  F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
  [ "$F" -ge 16 ] || { echo DISQUE_INSUFFISANT; exit 1; }
  $VTR --standalone --nproc_per_node 2 scripts/train_ssl.py --config configs/training/stage3.yaml --out $O > $R/stage3.log 2>&1 || { echo STAGE3_KO; grep -v -i warn $R/stage3.log | tail -n 30 | cut -c1-400; exit 1; }
fi
$VPY -I scripts/summarize_run.py $O > $R/stage3_summary.md
grep -E 'ALLOCATEUR|CHECKPOINT|ARRET|ANOMALIE disque' $R/stage3.log | cut -c1-300
tail -n 1 $R/stage3_summary.md
echo STAGE3_OK $(date -u +%H:%M:%S)
for P in $S3 $S5; do (cd $(dirname $P) && sha256sum -c state.pt.sha256) || { echo SHA_KO $P; exit 1; }; done
echo "$OSHA  $ORIG" | sha256sum -c || { echo SHA_ORIG_KO; exit 1; }
mkdir -p $E/tone $E/ctc
cp -n $OLD/split.json $E/split.json || exit 1
T=$E/tone
for f in seg_val_0 seg_val_1 seg_A_0 seg_A_1; do cp -n $OLD/tone/$f.pkl $T/$f.pkl || exit 1; done
for N in s3000 s5000; do
  EP=$S3; [ $N = s5000 ] && EP=$S5
  if [ ! -s $T/probes_$N.json ]; then
    rm -f $T/f_*
    F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
    [ "$F" -ge 10 ] || { echo DISQUE_INSUFFISANT_SONDE; exit 1; }
    P=""
    for g in 0 1; do
      { CUDA_VISIBLE_DEVICES=$g $VPY -I downstream/tone/extract_omni.py --segs $T/seg_val_$g.pkl --enc orig=$ORIG --enc $N=$EP --orig-sha $OSHA --out $T/f_val_$g &&
        CUDA_VISIBLE_DEVICES=$g $VPY -I downstream/tone/extract_omni.py --segs $T/seg_A_$g.pkl --enc orig=$ORIG --enc $N=$EP --orig-sha $OSHA --out $T/f_A_$g; } > $T/extract_$N-$g.log 2>&1 &
      P="$P $!"
    done
    rc=0; for p in $P; do wait $p || rc=1; done
    [ $rc -eq 0 ] || { echo EXTRACTION_KO $N; grep -v -i warn $T/extract_$N-0.log $T/extract_$N-1.log | tail -n 30 | cut -c1-400; exit 1; }
    grep -h RATIO $T/extract_$N-0.log $T/extract_$N-1.log | cut -c1-300
    CUDA_VISIBLE_DEVICES=0 $VPY -I downstream/tone/fit_probes.py --val $T/f_val_0,$T/f_val_1 --train $T/f_A_0,$T/f_A_1 --encs orig,$N --out $T/probes_$N.json > $T/fit_$N.log 2>&1 || { echo SONDE_FIT_KO $N; grep -v -i warn $T/fit_$N.log | tail -n 30; exit 1; }
    rm -f $T/f_*
  fi
  grep -E 'syllabes|SONDE|CHOIX|COMPARAISON|MEME_COUCHE' $T/fit_$N.log | cut -c1-300
  echo SONDE_OK $N $(date -u +%H:%M:%S)
done
df -h /workspace | tail -n 1
CT=$E/ctc
COMMON="--steps 3000 --warmup 500 --freeze-steps 500 --enc-lr 5e-5 --head-lr 5e-4 --max-sec 120 --ckpt-layers --eval-every 1000 --log-every 100 --workers 6 --no-norm"
run_ctc(){
  N=$1; EP=$2; SEED=$3
  if [ ! -e $CT/$N/done ]; then
    [ -e $CT/$N ] && { echo SORTIE_PARTIELLE $N; return 1; }
    $TRS --standalone --nproc_per_node 2 downstream/asr/train_ctc_fon.py --out $CT/$N --encoder $EP $COMMON --seed $SEED > $CT/$N.log 2>&1 || { echo CTC_KO $N; grep -v -i warn $CT/$N.log | tail -n 30 | cut -c1-400; return 1; }
  fi
  grep -E 'EVAL|FIN' $CT/$N.log | cut -c1-400
  echo CTC_OK $N $(date -u +%H:%M:%S)
}
cmpc(){
  $SYSPY -I downstream/asr/compare_ctc.py --a $1 --b $2 --out $E/cmp_$3.json > $E/cmp_$3.log 2>&1 || { echo COMPARE_KO $3; tail -n 20 $E/cmp_$3.log; return 1; }
  echo CMP $3; grep 'RES pas 3000' $E/cmp_$3.log | cut -c1-1200
}
run_ctc s3000 $S3 20261209 || exit 1
run_ctc s5000 $S5 20261209 || exit 1
cmpc orig=$OLD/ctc/orig s3000=$CT/s3000 orig_s3000 || exit 1
cmpc orig=$OLD/ctc/orig s5000=$CT/s5000 orig_s5000 || exit 1
cmpc s3000=$CT/s3000 s5000=$CT/s5000 s3000_s5000 || exit 1
B=$($SYSPY -I - $CT/s3000 $CT/s5000 <<'PY'
import json,sys
best=min(sys.argv[1:],key=lambda d:[json.loads(l) for l in open(d+'/metrics.jsonl')][-1]['composite'])
print(best.rstrip('/').split('/')[-1])
PY
)
echo MEILLEUR_PAS_CTC_GRAINE1 $B
BP=$S3; [ "$B" = s5000 ] && BP=$S5
run_ctc orig_g2 $ORIG 20261210 || exit 1
run_ctc $B-g2 $BP 20261210 || exit 1
cmpc orig_g2=$CT/orig_g2 $B-g2=$CT/$B-g2 g2 || exit 1
for P in $S3 $S5; do (cd $(dirname $P) && sha256sum -c state.pt.sha256); done
(cd /workspace/zindi && sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'); echo SHA_APRES_VERIFIE
du -sh $E $O; df -h /workspace | tail -n 1
touch $E/done; echo FIN_TOUT $(date -u +%H:%M:%S)
