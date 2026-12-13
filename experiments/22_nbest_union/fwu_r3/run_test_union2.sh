#!/bin/bash
# Transcription du test avec le systeme union (scripts/infer_union.py), 14 processus a 1 thread, puis syllabification officielle.
# Usage : run_test_union2.sh SYS FW OUT N. Aucune soumission existante modifiee.
set -u
SYS=$1; FW=$2; OUT=$3; N=$4
cd /workspace/zindi || exit 1
export PYTHONUNBUFFERED=1
[ -e $OUT ] && { echo DEJA_PRESENT $OUT; exit 1; }
mkdir -p $OUT/shards
sha256sum sub_*/submission.csv > $OUT/subs_existantes_sha256.txt
echo SEL $(cat $FW/sel.json)
echo DEBUT_TEST $(date -u +%H:%M:%S)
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
print('clips',len(rows),'shards',n,'heures max par shard %.2f'%(max(load)/3600),flush=True)
PY
PIDS=''
for j in $(seq 0 $((N-1))); do
  MALLOC_ARENA_MAX=2 taskset -c $j python -I scripts/infer_union.py --csv $OUT/shards/in_$j.csv --root data --output $OUT/shards/out_$j.csv --stats $OUT/shards/stats_$j.json --weights $SYS --fw $FW > $OUT/shards/log_$j.txt 2>&1 &
  PIDS="$PIDS $!"
done
rc=0
for p in $PIDS; do wait $p || rc=1; done
[ $rc -eq 0 ] || { echo SHARD_KO; for j in $(seq 0 $((N-1))); do [ -s $OUT/shards/out_$j.csv ] || { echo KO $j; grep -vi warn $OUT/shards/log_$j.txt | tail -n 8; }; done; exit 1; }
echo FIN_SHARDS $(date -u +%H:%M:%S)
python -I - "$OUT" "$N" <<'PY'
import csv,sys,json
sys.path.insert(0,'/workspace/zindi/official')
from syllabify import syllabify
out,n=sys.argv[1],int(sys.argv[2])
hyp={}; st={}
for j in range(n):
    for r in csv.DictReader(open(f'{out}/shards/out_{j}.csv',encoding='utf-8')): hyp[r['id']]=r['transcription']
    for k,v in json.load(open(f'{out}/shards/stats_{j}.json')).items(): st[k]=st.get(k,0)+v
ids=[r['ID'] for r in csv.DictReader(open('/workspace/zindi/data/SampleSubmission.csv',encoding='utf-8-sig'))]
miss=[i for i in ids if i not in hyp]
w=csv.writer(open(f'{out}/plain.csv','w',encoding='utf-8',newline='')); w.writerow(['id','transcription'])
for i in ids: w.writerow([i,hyp.get(i,'')])
w=csv.writer(open(f'{out}/submission.csv','w',encoding='utf-8',newline='')); w.writerow(['ID','Target'])
for i in ids: w.writerow([i,syllabify(hyp.get(i,''))])
print('lignes',len(ids),'manquantes',len(miss),'vides',sum(1 for i in ids if not hyp.get(i,'').strip()),flush=True)
print('stats',json.dumps(st),flush=True)
for ref in ('sub_union_fw4','sub_w2vclean_xsel','sub_jml_avg3h_xsel'):
    k={r['id']:r['transcription'] for r in csv.DictReader(open('/workspace/zindi/'+ref+'/plain.csv',encoding='utf-8'))}
    print('differences_vs',ref,sum(1 for i in ids if k.get(i,'')!=hyp.get(i,'')),'sur',len(ids),flush=True)
PY
sha256sum -c $OUT/subs_existantes_sha256.txt | grep -v ': OK'; echo SUBS_EXISTANTES_VERIFIEES
sha256sum $OUT/submission.csv $OUT/plain.csv
echo FIN_TEST $(date -u +%H:%M:%S)
