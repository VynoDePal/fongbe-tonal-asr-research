#!/bin/bash
# FonW2V : controle de reprise relance (pas 50 -> 100) avec l'allocateur expandable_segments (aucun effet numerique),
# dans un nouveau dossier, puis comparaison et resumes. Aucun pas au-dela de 100.
cd /workspace/fonw2v/code_r2 || exit 1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/workspace/omni-venv/bin/python
TR=/workspace/omni-venv/bin/torchrun
R=/workspace/fonw2v/runs
O=$R/stage1_resume2
[ -e $O ] && { echo DEJA_PRESENT; exit 1; }
ps -eo args | grep -E 'torchrun|train_ssl' | grep -v grep && { echo GPU_OCCUPE; exit 1; }
C=$R/stage1/ckpt_step000050/state.pt
(cd $R/stage1/ckpt_step000050 && sha256sum -c state.pt.sha256) || { echo SHA_CKPT50_KO; exit 1; }
echo DEBUT $(date -u +%H:%M:%S)
$TR --standalone --nproc_per_node 2 scripts/train_ssl.py --config configs/training/stage1.yaml --out $O --resume $C --no-save --no-validate > $R/stage1_resume2.log 2>&1 || { echo REPRISE_KO; grep -v -i warn $R/stage1_resume2.log | grep -E 'Error|PAS' | tail -n 8 | cut -c1-400; exit 1; }
grep -E 'REPRISE|FIN' $R/stage1_resume2.log | cut -c1-300
$PY -I scripts/compare_runs.py $R/stage1/metrics.jsonl $O/metrics.jsonl
$PY -I scripts/summarize_run.py $R/stage0 > $R/stage0_summary.md
$PY -I scripts/summarize_run.py $R/stage1 > $R/stage1_summary.md
$PY -I scripts/summarize_run.py $O > $R/stage1_resume2_summary.md
cat $R/stage1_summary.md
echo =====MEM
$PY -I - $R/stage1/metrics.jsonl $O/metrics.jsonl <<'PY'
import json,sys
for p in sys.argv[1:]:
    r=[json.loads(l) for l in open(p)]
    m=[x for x in r if 'mem_reserved_go' in x]
    print(p.split('/')[-2],'alloc_max',max(max(x['mem_alloc_go']) for x in m),'reserve_max',max(max(x['mem_reserved_go']) for x in m),'pas_temps_median',sorted(x['step_time_s'] for x in m)[len(m)//2],'debit_median',sorted(x['throughput_audio_s_per_s'] for x in m)[len(m)//2])
PY
du -sh $R/*; df -h /workspace | tail -n 1
echo FIN_TOUT $(date -u +%H:%M:%S)
