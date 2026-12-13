#!/bin/bash
# Test SVD (simple et blanchie) de XLS-R fine-tune (runs/xlsr_ext/best.pt) sans reentrainement : XLS-R seul en glouton + bootstrap,
# puis role de verificateur dans le systeme a3h + AJ_5 (N-best diag_avgsc/nb_avgsc3h.pkl) contre XLS-R d'origine,
# a budget RTF identique (0.4615) et a budget ajuste a la vitesse mesuree. Cout CPU INT8 un coeur. Sources en lecture seule.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_svdx; mkdir -p $O logs
[ -e $O/done ] && { echo DEJA_FAIT; exit 1; }
for f in svd_xlsr_dump.py svd_xlsr_cpu.py svd_xlsr_rtf.py greedy_boot.py sel_avg70_v.py cmp_align.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
[ -s runs/xlsr_ext/best.pt ] && [ -s lm/val_logprobs_xlsr_ext.pkl ] && [ -s diag_avgsc/nb_avgsc3h.pkl ] || { echo ENTREES_ABSENTES; exit 1; }
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ $F -ge 3 ] || { echo DISQUE_INSUFFISANT; exit 1; }
sha256sum runs/xlsr_ext/best.pt lm/val_logprobs_xlsr_ext.pkl diag_avgsc/nb_avgsc3h.pkl > $O/inputs_sha256.txt
echo DEBUT $(date -u +%H:%M:%S)
taskset -c 2 python -I scripts/svd_xlsr_cpu.py 1.0,0.9,0.8,0.7,0.6 10 $O/cpu.json > logs/svdx_cpu.log 2>&1 &
PC=$!
taskset -c 4-9 python -I scripts/svd_xlsr_dump.py --mode plain --rhos 0.9,0.8,0.7,0.6 --gpu 0 > logs/svdx_plain.log 2>&1 &
P0=$!
taskset -c 10-15 python -I scripts/svd_xlsr_dump.py --mode white --rhos 0.9,0.8,0.7,0.6 --gpu 1 > logs/svdx_white.log 2>&1 &
P1=$!
wait $P0 || { echo PLAIN_KO; tail -n 20 logs/svdx_plain.log; exit 1; }
wait $P1 || { echo WHITE_KO; tail -n 20 logs/svdx_white.log; exit 1; }
grep -h -E '^(matrices|calibration|svd|RHO)' logs/svdx_plain.log logs/svdx_white.log | cut -c1-300
echo FIN_DUMP $(date -u +%H:%M:%S)
V='p90 p80 p70 p60 w90 w80 w70 w60'
M=x=lm/val_logprobs_xlsr_ext.pkl; for v in $V; do M=$M' '$v=lm/val_logprobs_xlsr_svd$v.pkl; done
python3 -I scripts/greedy_boot.py x $M $O/greedy_vs_xlsr.json > logs/svdx_greedy.log 2>&1 || { echo GREEDY_KO; tail -n 20 logs/svdx_greedy.log; exit 1; }
grep GLOUTON logs/svdx_greedy.log | cut -c1-700
wait $PC || { echo CPU_KO; tail -n 20 logs/svdx_cpu.log; exit 1; }
grep -E '^CPU' logs/svdx_cpu.log
taskset -c 0-13 python -I scripts/sel_avg70_v.py --nb diag_avgsc/nb_avgsc3h.pkl --lp lm/val_logprobs_xlsr_ext.pkl --rtf-kd 0.4615 --out $O/sel_ref.json --dump $O/sel_ref.pkl --procs 12 > logs/svdx_sel_ref.log 2>&1 || { echo SEL_REF_KO; tail -n 20 logs/svdx_sel_ref.log; exit 1; }
echo CHOIX ref; grep CHOIX logs/svdx_sel_ref.log | head -n 1 | cut -c1-900
for v in $V; do
  R=0.$(echo $v | cut -c2)
  K=$(python3 -I scripts/svd_xlsr_rtf.py $O/cpu.json $R)
  for b in fixe:0.4615 ajuste:$K; do IFS=: read BN BK <<< $b
    taskset -c 0-13 python -I scripts/sel_avg70_v.py --nb diag_avgsc/nb_avgsc3h.pkl --lp lm/val_logprobs_xlsr_svd$v.pkl --rtf-kd $BK --out $O/sel_$v-$BN.json --dump $O/sel_$v-$BN.pkl --procs 12 > logs/svdx_sel_$v-$BN.log 2>&1 || { echo SEL_KO $v $BN; tail -n 20 logs/svdx_sel_$v-$BN.log; exit 1; }
    echo CHOIX $v $BN rtf_kd $BK; grep CHOIX logs/svdx_sel_$v-$BN.log | head -n 1 | cut -c1-900
    python -I scripts/cmp_align.py $O/sel_ref.pkl $O/sel_$v-$BN.pkl $O/cmp_$v-$BN.json > logs/svdx_cmp_$v-$BN.log 2>&1
    echo CMP $v $BN vs ref; grep RESUME logs/svdx_cmp_$v-$BN.log | cut -c1-3000
  done
done
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)
