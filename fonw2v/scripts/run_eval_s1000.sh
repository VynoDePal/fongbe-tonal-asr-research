#!/bin/bash
# FonW2V : evaluation du pas 1 000 (runs/stage2/ckpt_step001000) face a omniASR_W2V_300M d'origine. Aucun entrainement SSL.
# 1. sondes tonales lineaires couche par couche (segments W2V-BERT communs, encodeurs geles, audio brut) ;
# 2. fine-tuning CTC court a budget identique (3 000 pas, meme recette, meme graine), glouton sans KenLM, bootstrap apparie.
set -u
C=/workspace/fonw2v/code_r4
cd $C || exit 1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
SYSPY=python3
TRS=torchrun
VPY=/workspace/omni-venv/bin/python
D=/workspace/fonw2v/eval_s1000
ORIG=/workspace/fonw2v_audit/ckpt/omniASR-W2V-300M.pt
OSHA=1954d9c45f9f0b8ab15956601f5acac8f85f3c21c32f811a40993b82e5a4c5b0
FT=/workspace/fonw2v/runs/stage2/ckpt_step001000/state.pt
[ -e $D/done ] && { echo DEJA_FAIT; exit 1; }
mkdir -p $D/tone $D/ctc
ps -eo args | grep -E 'torchrun|train_ssl|train_ctc|infer_selx' | grep -v grep && { echo GPU_OCCUPE; exit 1; }
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ "$F" -ge 14 ] || { echo DISQUE_INSUFFISANT; exit 1; }
(cd $(dirname $FT) && sha256sum -c state.pt.sha256) || { echo SHA_FT_KO; exit 1; }
echo "$OSHA  $ORIG" | sha256sum -c || { echo SHA_ORIG_KO; exit 1; }
sha256sum /workspace/zindi/runs/w2v/best.pt > $D/w2v_sha256.txt
$SYSPY -c 'import torch,transformers;print("SYS torch",torch.__version__,"transformers",transformers.__version__)'
echo DEBUT $(date -u +%H:%M:%S)
[ -s $D/split.json ] || $SYSPY -I /workspace/zindi/scripts/probe_split.py --out $D/split.json > $D/split.log 2>&1 || { echo SPLIT_KO; tail -n 20 $D/split.log; exit 1; }
grep -o '"clips": {[^]]*' $D/split.log | cut -c1-400
T=$D/tone; SM=$T/smoke
if [ ! -s $T/probes.json ]; then
  if [ ! -e $T/smoke_ok ]; then
    rm -rf $SM; mkdir -p $SM
    { CUDA_VISIBLE_DEVICES=0 $SYSPY -I downstream/tone/align_w2vbert.py --split $D/split.json --set val --limit 40 --out $SM/seg_val.pkl &&
      CUDA_VISIBLE_DEVICES=0 $SYSPY -I downstream/tone/align_w2vbert.py --split $D/split.json --set A --limit 40 --out $SM/seg_A.pkl &&
      CUDA_VISIBLE_DEVICES=0 $VPY -I downstream/tone/extract_omni.py --segs $SM/seg_val.pkl --enc orig=$ORIG --enc s1000=$FT --orig-sha $OSHA --out $SM/f_val &&
      CUDA_VISIBLE_DEVICES=0 $VPY -I downstream/tone/extract_omni.py --segs $SM/seg_A.pkl --enc orig=$ORIG --enc s1000=$FT --orig-sha $OSHA --out $SM/f_A &&
      CUDA_VISIBLE_DEVICES=0 $VPY -I downstream/tone/fit_probes.py --val $SM/f_val --train $SM/f_A --encs orig,s1000 --boot 50 --out $SM/probes.json; } > $T/smoke.log 2>&1 || { echo SONDE_SMOKE_KO; grep -v -i warn $T/smoke.log | tail -n 30 | cut -c1-400; exit 1; }
    grep -E 'FIN_|RATIO|CHOIX' $T/smoke.log | cut -c1-400
    rm -rf $SM; touch $T/smoke_ok; echo SONDE_SMOKE_OK $(date -u +%H:%M:%S)
  fi
  P=""
  for g in 0 1; do
    ( [ -s $T/seg_val_$g.pkl ] || CUDA_VISIBLE_DEVICES=$g $SYSPY -I downstream/tone/align_w2vbert.py --split $D/split.json --set val --part $g --parts 2 --out $T/seg_val_$g.pkl ) &&
    ( [ -s $T/seg_A_$g.pkl ] || CUDA_VISIBLE_DEVICES=$g $SYSPY -I downstream/tone/align_w2vbert.py --split $D/split.json --set A --part $g --parts 2 --out $T/seg_A_$g.pkl ) &&
    ( [ -s $T/f_val_$g\_meta.pkl ] || CUDA_VISIBLE_DEVICES=$g $VPY -I downstream/tone/extract_omni.py --segs $T/seg_val_$g.pkl --enc orig=$ORIG --enc s1000=$FT --orig-sha $OSHA --out $T/f_val_$g ) &&
    ( [ -s $T/f_A_$g\_meta.pkl ] || CUDA_VISIBLE_DEVICES=$g $VPY -I downstream/tone/extract_omni.py --segs $T/seg_A_$g.pkl --enc orig=$ORIG --enc s1000=$FT --orig-sha $OSHA --out $T/f_A_$g ) > $T/part$g.log 2>&1 &
    P="$P $!"
  done
  rc=0; for p in $P; do wait $p || rc=1; done
  [ $rc -eq 0 ] || { echo SONDE_EXTRACTION_KO; grep -v -i warn $T/part0.log $T/part1.log | tail -n 30 | cut -c1-400; exit 1; }
  grep -h -E 'FIN_|RATIO' $T/part0.log $T/part1.log | cut -c1-400
  CUDA_VISIBLE_DEVICES=0 $VPY -I downstream/tone/fit_probes.py --val $T/f_val_0,$T/f_val_1 --train $T/f_A_0,$T/f_A_1 --encs orig,s1000 --out $T/probes.json > $T/fit.log 2>&1 || { echo SONDE_FIT_KO; grep -v -i warn $T/fit.log | tail -n 30; exit 1; }
fi
grep -E 'syllabes|SONDE|CHOIX|COMPARAISON|MEME_COUCHE' $T/fit.log | cut -c1-400
echo SONDES_OK $(date -u +%H:%M:%S)
df -h /workspace | tail -n 1
CT=$D/ctc
COMMON="--steps 3000 --warmup 500 --freeze-steps 500 --enc-lr 5e-5 --head-lr 5e-4 --max-sec 120 --ckpt-layers --eval-every 1000 --log-every 100 --workers 6 --no-norm --seed 20261209"
if [ ! -e $CT/smoke_ok ]; then
  rm -rf $CT/smoke
  $TRS --standalone --nproc_per_node 2 downstream/asr/train_ctc_fon.py --out $CT/smoke --encoder $FT --steps 20 --warmup 5 --freeze-steps 5 --eval-every 20 --eval-limit 16 --log-every 5 --max-sec 120 --ckpt-layers --workers 4 --no-norm > $CT/smoke.log 2>&1 || { echo CTC_SMOKE_KO; grep -v -i warn $CT/smoke.log | tail -n 30 | cut -c1-400; exit 1; }
  grep -E 'cles|EVAL|FIN' $CT/smoke.log | cut -c1-400
  rm -rf $CT/smoke; touch $CT/smoke_ok; echo CTC_SMOKE_OK $(date -u +%H:%M:%S)
fi
for N in orig s1000; do
  E=$ORIG; [ $N = s1000 ] && E=$FT
  if [ ! -e $CT/$N/done ]; then
    [ -e $CT/$N ] && { echo SORTIE_PARTIELLE $N; exit 1; }
    $TRS --standalone --nproc_per_node 2 downstream/asr/train_ctc_fon.py --out $CT/$N --encoder $E $COMMON > $CT/$N.log 2>&1 || { echo CTC_KO $N; grep -v -i warn $CT/$N.log | tail -n 30 | cut -c1-400; exit 1; }
  fi
  grep -E 'cles|train |EVAL|FIN' $CT/$N.log | cut -c1-500
  echo CTC_OK $N $(date -u +%H:%M:%S)
done
$SYSPY -I downstream/asr/compare_ctc.py --a orig=$CT/orig --b s1000=$CT/s1000 --out $D/ctc_compare.json > $D/ctc_compare.log 2>&1 || { echo COMPARE_KO; tail -n 20 $D/ctc_compare.log; exit 1; }
cat $D/ctc_compare.log | cut -c1-1500
(cd $(dirname $FT) && sha256sum -c state.pt.sha256)
sha256sum -c $D/w2v_sha256.txt
sha256sum -c /workspace/zindi/diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
du -sh $D; df -h /workspace | tail -n 1
touch $D/done; echo FIN_TOUT $(date -u +%H:%M:%S)
