#!/bin/bash
# Moyennes de poids a3h + w2vsy2 (poids a3h 0,5 et 0,7) evaluees sans ecrire de checkpoint, sous deux configurations d'inference :
# a3h (caracteres 8/12/16/20, tetes syllabes retirees) et sy2 (caracteres 8/16 + syllabes 4/12/20, tete syllabes de w2vsy2).
# Puis glouton + bootstrap, KenLM AJ_5 + bootstrap, N-best + verification XLS-R et bootstrap apparie contre a3h. Sources en lecture seule.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_avgsy
ps aux | grep -q '[t]rain_w2vbert' && { echo ENTRAINEMENT_ACTIF; exit 1; }
for f in avg_sy2_dump.py greedy_boot.py eval_lm_boot.py wnb_prepare.py sel_avg70_v.py cmp_align.py scctc.py scctc_h.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
[ -s runs/avgsc3h/best.pt ] && [ -s runs/w2vsy2/best.pt ] && [ -s lm/val_logprobs_avgsc3h.pkl ] && [ -s lm/val_logprobs_w2vsy2.pkl ] && [ -s lm/val_logprobs_xlsr_ext_int8.pkl ] && [ -s diag_avgsc/sel_avgsc3h.pkl ] || { echo ENTREES_ABSENTES; exit 1; }
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ "$F" -ge 2 ] || { echo DISQUE_INSUFFISANT; exit 1; }
mkdir -p $O logs
sha256sum runs/avgsc3h/best.pt runs/w2vsy2/best.pt lm/val_logprobs_avgsc3h.pkl lm/val_logprobs_w2vsy2.pkl lm/val_logprobs_xlsr_ext_int8.pkl > $O/inputs_sha256.txt
echo DEBUT $(date -u +%H:%M:%S)
dump() { CUDA_VISIBLE_DEVICES=$1 python -I scripts/avg_sy2_dump.py $2 $3 lm/val_logprobs_avgsy_$4.pkl > logs/avgsy_dump_$4.log 2>&1; }
dump 0 0.5 a3h a50 & P1=$!
dump 1 0.7 a3h a70 & P2=$!
wait $P1 || { echo DUMP_KO a50; tail -n 20 logs/avgsy_dump_a50.log; exit 1; }
wait $P2 || { echo DUMP_KO a70; tail -n 20 logs/avgsy_dump_a70.log; exit 1; }
dump 0 0.5 sy2 s50 & P1=$!
dump 1 0.7 sy2 s70 & P2=$!
wait $P1 || { echo DUMP_KO s50; tail -n 20 logs/avgsy_dump_s50.log; exit 1; }
wait $P2 || { echo DUMP_KO s70; tail -n 20 logs/avgsy_dump_s70.log; exit 1; }
grep -h moyenne logs/avgsy_dump_*.log
echo FIN_DUMP $(date -u +%H:%M:%S)
M="a3h=lm/val_logprobs_avgsc3h.pkl sy2=lm/val_logprobs_w2vsy2.pkl a50=lm/val_logprobs_avgsy_a50.pkl a70=lm/val_logprobs_avgsy_a70.pkl s50=lm/val_logprobs_avgsy_s50.pkl s70=lm/val_logprobs_avgsy_s70.pkl"
python3 -I scripts/greedy_boot.py a3h $M $O/greedy_vs_a3h.json > logs/avgsy_greedy.log 2>&1 || { echo GREEDY_KO; tail -n 20 logs/avgsy_greedy.log; exit 1; }
grep GLOUTON logs/avgsy_greedy.log | cut -c1-900
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models $(echo $M | tr ' ' ',') --ref a3h --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --procs 14 --out $O/eval_AJ5_vs_a3h.json > logs/avgsy_eval.log 2>&1 || { echo EVAL_KO; tail -n 20 logs/avgsy_eval.log; exit 1; }
grep -E '^RES|FIN_EVAL' logs/avgsy_eval.log | cut -c1-1500
for v in a50 a70 s50 s70; do
  taskset -c 0-13 python -I scripts/wnb_prepare.py --pkl lm/val_logprobs_avgsy_$v.pkl --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --all --beams 32 --K 16 --procs 14 --out $O/nb_$v.pkl > logs/avgsy_nb_$v.log 2>&1 || { echo NB_KO $v; exit 1; }
  taskset -c 0-13 python -I scripts/sel_avg70_v.py --nb $O/nb_$v.pkl --lp lm/val_logprobs_xlsr_ext_int8.pkl --rtf-kd 0.4615 --out $O/sel_$v.json --dump $O/sel_$v.pkl --procs 12 > logs/avgsy_sel_$v.log 2>&1 || { echo SEL_KO $v; exit 1; }
  echo CHOIX_$v; grep CHOIX logs/avgsy_sel_$v.log | head -n 1 | cut -c1-1200
  python -I scripts/cmp_align.py diag_avgsc/sel_avgsc3h.pkl $O/sel_$v.pkl $O/cmp_$v-vs-a3h.json > logs/avgsy_cmp_$v.log 2>&1
  echo CMP $v vs a3h; grep RESUME logs/avgsy_cmp_$v.log | cut -c1-3000
done
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)
