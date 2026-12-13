#!/bin/bash
# Transcription du test : avg70 INT8 + KenLM FULL_5, puis verification XLS-R INT8 (systeme A), 1 thread par processus, puis syllabification officielle.
# Meme chaine que run_test_kdsel.sh, seuls le script (infer_selx.py) et le verificateur changent.
set -euo pipefail
SYS=$1; VER=$2; OUT=$3; N=${4:-14}
cd /workspace/zindi
mkdir -p $OUT/shards
sha256sum sub_avg70_kdsel/submission.csv sub_avg70_kdsel/plain.csv > $OUT/kdsel_sha256.txt
python -I - "$OUT" "$N" <<'PY'
import csv,sys,wave
out,n=sys.argv[1],int(sys.argv[2])
rows=list(csv.DictReader(open('/workspace/zindi/data/Test.csv',encoding='utf-8-sig')))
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
  MALLOC_ARENA_MAX=2 taskset -c $j python -I scripts/infer_selx.py --csv $OUT/shards/in_$j.csv --root data --output $OUT/shards/out_$j.csv --base-output $OUT/shards/base_$j.csv --stats $OUT/shards/stats_$j.json --weights $SYS --kd $VER > $OUT/shards/log_$j.txt 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait $p || rc=1; done
[ $rc -eq 0 ] || { echo SHARD_KO; exit 1; }
python -I - "$OUT" "$N" <<'PY'
import csv,sys,json
sys.path.insert(0,'/workspace/zindi/official')
from syllabify import syllabify
out,n=sys.argv[1],int(sys.argv[2])
hyp={}; base={}; st=dict(tranches_reclassees=0,choix_modifies=0,audio_verif_s=0.0)
for j in range(n):
    for r in csv.DictReader(open(f'{out}/shards/out_{j}.csv',encoding='utf-8')): hyp[r['id']]=r['transcription']
    for r in csv.DictReader(open(f'{out}/shards/base_{j}.csv',encoding='utf-8')): base[r['id']]=r['transcription']
    s=json.load(open(f'{out}/shards/stats_{j}.json'))
    for k in st: st[k]+=s[k]
ids=[r['ID'] for r in csv.DictReader(open('/workspace/zindi/data/SampleSubmission.csv',encoding='utf-8-sig'))]
miss=[i for i in ids if i not in hyp]
w=csv.writer(open(f'{out}/plain.csv','w',encoding='utf-8',newline='')); w.writerow(['id','transcription'])
for i in ids: w.writerow([i,hyp.get(i,'')])
w=csv.writer(open(f'{out}/submission.csv','w',encoding='utf-8',newline='')); w.writerow(['ID','Target'])
for i in ids: w.writerow([i,syllabify(hyp.get(i,''))])
print('lignes',len(ids),'manquantes',len(miss),'vides',sum(1 for i in ids if not hyp.get(i,'').strip()))
print('stats',json.dumps(st))
kd={r['id']:r['transcription'] for r in csv.DictReader(open('/workspace/zindi/sub_avg70_kdsel/plain.csv',encoding='utf-8'))}
print('base_identique_passe1_kdsel', sum(1 for i in ids if base.get(i,'')==hyp.get(i,'')), 'lignes_modifiees_par_xlsr', sum(1 for i in ids if base.get(i,'')!=hyp.get(i,'')))
print('differences_vs_avg70_kdsel', sum(1 for i in ids if kd.get(i,'')!=hyp.get(i,'')), 'sur', len(ids))
PY
sha256sum -c $OUT/kdsel_sha256.txt
sha256sum -c logs/xlsr_ext_best_sha256.txt
sha256sum $OUT/submission.csv $OUT/plain.csv
echo FIN
