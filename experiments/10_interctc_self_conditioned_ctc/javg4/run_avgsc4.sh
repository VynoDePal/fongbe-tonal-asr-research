#!/bin/bash
# Moyennes de poids a3h + prolongements (avg_sc4.py), log-probabilites de validation, glouton + bootstrap, KenLM AJ_5 + bootstrap (reference a3h),
# N-best + verification XLS-R + bootstrap apparie contre a3h. Sources en lecture seule. Aucun entrainement.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_avgsc4; mkdir -p $O logs
[ -e $O/done ] && { echo DEJA_FAIT; exit 1; }
for n in avgsc4b avgsc4a avgsc4ab; do [ -e runs/$n ] && { echo DEJA_PRESENT $n; exit 1; }; done
for f in avg_sc4.py dump_val_logprobs_sc.py eval_lm_boot.py greedy_boot.py wnb_prepare.py sel_avg70_v.py cmp_align.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
[ -s runs/w2vsc4a/best.pt ] && [ -s runs/w2vsc4b/best.pt ] && [ -s diag_avgsc/sel_avgsc3h.pkl ] && [ -s lm/val_logprobs_avgsc3h.pkl ] && [ -s lm/val_logprobs_xlsr_ext_int8.pkl ] || { echo ENTREES_ABSENTES; exit 1; }
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ "$F" -ge 10 ] || { echo DISQUE_INSUFFISANT; exit 1; }
sha256sum runs/avgsc3h/best.pt runs/w2vsc4a/best.pt runs/w2vsc4b/best.pt > $O/inputs_sha256.txt
echo DEBUT $(date -u +%H:%M:%S)
python -I scripts/avg_sc4.py > logs/avgsc4.log 2>&1 || { echo AVG_KO; tail -n 20 logs/avgsc4.log; exit 1; }
grep -E 'cles|ecrit|FIN' logs/avgsc4.log | cut -c1-400
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_logprobs_sc.py runs/avgsc4b/best.pt lm/val_logprobs_avgsc4b.pkl > logs/dump_val_avgsc4b.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 python -I scripts/dump_val_logprobs_sc.py runs/avgsc4a/best.pt lm/val_logprobs_avgsc4a.pkl > logs/dump_val_avgsc4a.log 2>&1 &
P2=$!
wait $P1 || { echo DUMP_KO4B; exit 1; }
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_logprobs_sc.py runs/avgsc4ab/best.pt lm/val_logprobs_avgsc4ab.pkl > logs/dump_val_avgsc4ab.log 2>&1 || { echo DUMP_KO4AB; exit 1; }
wait $P2 || { echo DUMP_KO4A; exit 1; }
echo FIN_DUMP $(date -u +%H:%M:%S)
python3 -I scripts/greedy_boot.py a3h a3h=lm/val_logprobs_avgsc3h.pkl e2=lm/val_logprobs_w2vsc4b.pkl a4b=lm/val_logprobs_avgsc4b.pkl a4a=lm/val_logprobs_avgsc4a.pkl a4ab=lm/val_logprobs_avgsc4ab.pkl $O/greedy_vs_a3h.json > logs/avgsc4_greedy.log 2>&1 || { echo GREEDY_KO; tail -n 20 logs/avgsc4_greedy.log; exit 1; }
grep GLOUTON logs/avgsc4_greedy.log | cut -c1-900
M=a3h=lm/val_logprobs_avgsc3h.pkl,a4b=lm/val_logprobs_avgsc4b.pkl,a4a=lm/val_logprobs_avgsc4a.pkl,a4ab=lm/val_logprobs_avgsc4ab.pkl
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models $M --ref a3h --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --procs 14 --out $O/eval_AJ5_vs_a3h.json > logs/avgsc4_eval.log 2>&1 || { echo EVAL_KO; tail -n 20 logs/avgsc4_eval.log; exit 1; }
grep -E '^RES|FIN_EVAL' logs/avgsc4_eval.log | cut -c1-1500
for n in avgsc4b avgsc4a avgsc4ab; do
  taskset -c 0-13 python -I scripts/wnb_prepare.py --pkl lm/val_logprobs_$n.pkl --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --all --beams 32 --K 16 --procs 14 --out $O/nb_$n.pkl > logs/avgsc4_nb_$n.log 2>&1 || { echo NB_KO $n; exit 1; }
  taskset -c 0-13 python -I scripts/sel_avg70_v.py --nb $O/nb_$n.pkl --lp lm/val_logprobs_xlsr_ext_int8.pkl --rtf-kd 0.4615 --out $O/sel_$n.json --dump $O/sel_$n.pkl --procs 12 > logs/avgsc4_sel_$n.log 2>&1 || { echo SEL_KO $n; exit 1; }
  echo CHOIX $n; grep CHOIX logs/avgsc4_sel_$n.log | head -n 1 | cut -c1-1200
  python -I scripts/cmp_align.py diag_avgsc/sel_avgsc3h.pkl $O/sel_$n.pkl $O/cmp_$n-vs-a3h.json > logs/avgsc4_cmp_$n.log 2>&1
  echo CMP $n vs a3h; grep RESUME logs/avgsc4_cmp_$n.log | cut -c1-3000
done
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)
