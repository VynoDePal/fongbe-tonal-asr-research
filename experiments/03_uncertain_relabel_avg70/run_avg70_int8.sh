#!/bin/bash
# Export INT8 d'avg70 (meme methode que system_w2v, KenLM A_5, alpha 0.5 beta 0.5), puis transcription des 3590 clips de validation
# avec infer_w2v.py (pipeline de production, decode(), CPU 1 thread par processus).
cd /workspace/zindi
export PYTHONUNBUFFERED=1
OUT=diag_unc/avg70_int8; N=14; mkdir -p $OUT/shards
python -I scripts/export_w2v.py runs/w2vavg70/best.pt system_w2vavg70 lm/A_5.bin lm/A.unigrams.txt 0.5 0.5 > logs/export_w2vavg70.log 2>&1 || { echo EXPORT_KO; exit 1; }
echo FIN_EXPORT
python -I - "$OUT" "$N" <<'PY'
import csv,sys
out,n=sys.argv[1],int(sys.argv[2])
rows=list(csv.DictReader(open('/workspace/zindi/diag_ens/val_all.csv',encoding='utf-8')))
rows=sorted(rows,key=lambda r:-float(r['duration'])); load=[0.0]*n; parts=[[] for _ in range(n)]
for r in rows:
    j=load.index(min(load)); parts[j].append(r); load[j]+=float(r['duration'])
for j,p in enumerate(parts):
    w=csv.writer(open(f'{out}/shards/in_{j}.csv','w',encoding='utf-8',newline='')); w.writerow(['id','audio_path'])
    for r in p: w.writerow([r['id'],r['audio_path']])
print('shards',n,'max h %.2f'%(max(load)/3600))
PY
pids=()
for j in $(seq 0 $((N-1))); do
  MALLOC_ARENA_MAX=2 taskset -c $j python -I scripts/infer_w2v.py --csv $OUT/shards/in_$j.csv --root data --output $OUT/shards/out_$j.csv --weights system_w2vavg70 > $OUT/shards/log_$j.txt 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
echo FIN_INFER
python -I scripts/score_avg70_int8.py > logs/score_avg70_int8.log 2>&1 || { echo SCORE_KO; exit 1; }
echo FIN_TOUT
