#!/bin/bash
# Transcription du test avec le systeme CPU INT8 (1 thread par processus), puis syllabification officielle.
set -euo pipefail
SYS=$1; OUT=$2; N=${3:-14}
cd /workspace/zindi
mkdir -p $OUT/shards
python -I - "$OUT" "$N" <<'PY'
import csv,sys
out,n=sys.argv[1],int(sys.argv[2])
rows=list(csv.DictReader(open('/workspace/zindi/data/Test.csv',encoding='utf-8-sig')))
import wave
def dur(p):
    with wave.open('/workspace/zindi/data/'+p) as w: return w.getnframes()/w.getframerate()
rows=sorted(rows,key=lambda r:-dur(r['audio_path']))
load=[0.0]*n; parts=[[] for _ in range(n)]
for r in rows:
    j=load.index(min(load)); parts[j].append(r); load[j]+=dur(r['audio_path'])
for j,p in enumerate(parts):
    w=csv.writer(open(f'{out}/shards/in_{j}.csv','w',encoding='utf-8',newline='')); w.writerow(['id','audio_path'])
    for r in p: w.writerow([r['id'],r['audio_path']])
print('shards',n,'heures max par shard %.2f'%(max(load)/3600))
PY
pids=()
for j in $(seq 0 $((N-1))); do
  taskset -c $j python -I scripts/infer_combo.py --csv $OUT/shards/in_$j.csv --root data --output $OUT/shards/out_$j.csv --weights $SYS > $OUT/shards/log_$j.txt 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
python -I - "$OUT" "$N" <<'PY'
import csv,sys
sys.path.insert(0,'/workspace/zindi/official')
from syllabify import syllabify
out,n=sys.argv[1],int(sys.argv[2])
hyp={}
for j in range(n):
    for r in csv.DictReader(open(f'{out}/shards/out_{j}.csv',encoding='utf-8')): hyp[r['id']]=r['transcription']
ids=[r['ID'] for r in csv.DictReader(open('/workspace/zindi/data/SampleSubmission.csv',encoding='utf-8-sig'))]
miss=[i for i in ids if i not in hyp]
w=csv.writer(open(f'{out}/plain.csv','w',encoding='utf-8',newline='')); w.writerow(['id','transcription'])
for i in ids: w.writerow([i,hyp.get(i,'')])
w=csv.writer(open(f'{out}/submission.csv','w',encoding='utf-8',newline='')); w.writerow(['ID','Target'])
for i in ids: w.writerow([i,syllabify(hyp.get(i,''))])
print('lignes',len(ids),'manquantes',len(miss),'vides',sum(1 for i in ids if not hyp.get(i,'').strip()))
PY
echo FIN

