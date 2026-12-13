#!/bin/bash
# Moyennes w2vsc2/w2vsc3/w2vsch, log-probabilites de validation, glouton + bootstrap, KenLM AJ_5 + bootstrap (reference sc2),
# N-best + verification XLS-R + bootstrap apparie contre w2vsc2. Sources en lecture seule.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_avgsc; mkdir -p $O
for n in avgsc23 avgsc3h avgsc23h; do [ -e runs/$n ] && { echo DEJA_PRESENT $n; exit 1; }; done
pgrep -f torchrun > /dev/null && { echo ENTRAINEMENT_ACTIF; exit 1; }
pgrep -f 'python -I scripts' > /dev/null && { echo PROCESSUS_ACTIF; exit 1; }
for f in dump_val_logprobs_sc.py eval_lm_boot.py wnb_prepare.py sel_avg70_v.py cmp_align.py greedy_boot.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
[ -s diag_w2vsc2/sel_sc2_AJ.pkl ] && [ -s lm/val_logprobs_w2vsch.pkl ] || { echo ENTREES_ABSENTES; exit 1; }
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ "$F" -ge 9 ] || { echo DISQUE_INSUFFISANT; exit 1; }
sha256sum runs/w2vsc2/best.pt runs/w2vsc3/best.pt runs/w2vsch/best.pt > $O/inputs_sha256.txt
echo DEBUT $(date -u +%H:%M:%S)
python -I scripts/avg_sc3.py > logs/avgsc.log 2>&1 || { echo AVG_KO; tail -n 20 logs/avgsc.log; exit 1; }
grep -E 'cles|ecrit|FIN' logs/avgsc.log | cut -c1-400
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_logprobs_sc.py runs/avgsc23/best.pt lm/val_logprobs_avgsc23.pkl > logs/dump_val_avgsc23.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 python -I scripts/dump_val_logprobs_sc.py runs/avgsc3h/best.pt lm/val_logprobs_avgsc3h.pkl > logs/dump_val_avgsc3h.log 2>&1 &
P2=$!
wait $P1 || { echo DUMP_KO23; exit 1; }
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_logprobs_sc.py runs/avgsc23h/best.pt lm/val_logprobs_avgsc23h.pkl > logs/dump_val_avgsc23h.log 2>&1 || { echo DUMP_KO23H; exit 1; }
wait $P2 || { echo DUMP_KO3H; exit 1; }
echo FIN_DUMP $(date -u +%H:%M:%S)
python3 -I scripts/greedy_boot.py sc2 sc2=lm/val_logprobs_w2vsc2.pkl sc3=lm/val_logprobs_w2vsc3.pkl sch=lm/val_logprobs_w2vsch.pkl a23=lm/val_logprobs_avgsc23.pkl a3h=lm/val_logprobs_avgsc3h.pkl a23h=lm/val_logprobs_avgsc23h.pkl $O/greedy_vs_sc2.json > logs/avgsc_greedy.log 2>&1 || { echo GREEDY_KO; tail -n 20 logs/avgsc_greedy.log; exit 1; }
grep GLOUTON logs/avgsc_greedy.log | cut -c1-900
M=sc2=lm/val_logprobs_w2vsc2.pkl,a23=lm/val_logprobs_avgsc23.pkl,a3h=lm/val_logprobs_avgsc3h.pkl,a23h=lm/val_logprobs_avgsc23h.pkl
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models $M --ref sc2 --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --procs 14 --out $O/eval_AJ5_vs_sc2.json > logs/avgsc_eval.log 2>&1 || { echo EVAL_KO; tail -n 20 logs/avgsc_eval.log; exit 1; }
grep -E '^RES|FIN_EVAL' logs/avgsc_eval.log | cut -c1-1500
for n in avgsc23 avgsc3h avgsc23h; do
  taskset -c 0-13 python -I scripts/wnb_prepare.py --pkl lm/val_logprobs_$n.pkl --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --all --beams 32 --K 16 --procs 14 --out $O/nb_$n.pkl > logs/avgsc_nb_$n.log 2>&1 || { echo NB_KO $n; exit 1; }
  taskset -c 0-13 python -I scripts/sel_avg70_v.py --nb $O/nb_$n.pkl --lp lm/val_logprobs_xlsr_ext_int8.pkl --rtf-kd 0.4615 --out $O/sel_$n.json --dump $O/sel_$n.pkl --procs 12 > logs/avgsc_sel_$n.log 2>&1 || { echo SEL_KO $n; exit 1; }
  echo CHOIX $n; grep CHOIX logs/avgsc_sel_$n.log | head -n 1 | cut -c1-1200
  python -I scripts/cmp_align.py diag_w2vsc2/sel_sc2_AJ.pkl $O/sel_$n.pkl $O/cmp_$n-vs-sc2.json > logs/avgsc_cmp_$n.log 2>&1
  echo CMP $n vs sc2; grep RESUME logs/avgsc_cmp_$n.log | cut -c1-3000
done
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
echo FIN_TOUT $(date -u +%H:%M:%S)
