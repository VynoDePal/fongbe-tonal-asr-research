#!/bin/bash
# Soumission union_fw4 : a3h INT8 + KenLM FULLJ_5 (system_avgsc3h_full, alpha 0.5, beta 0.5, faisceau 32), puis union avec le N-best
# de FonW2V fwft4 INT8 (system_fwu_fw4, meme KenLM) sur les tranches incertaines, reglage choisi sur les 1000 clips (sel.json).
# 14 processus a 1 thread, puis syllabification officielle. Aucune soumission existante modifiee.
set -u
cd /workspace/zindi || exit 1
export PYTHONUNBUFFERED=1
SYS=system_avgsc3h_full; FW=system_fwu_fw4; OUT=sub_union_fw4; N=14
[ -e $OUT ] && { echo DEJA_PRESENT $OUT; exit 1; }
ps -eo args | grep -E '[t]orchrun|[i]nfer_union|[i]nfer_selx|[m]easure_frugality' && { echo PROCESSUS_ACTIF; exit 1; }
for f in scripts/infer_union.py scripts/fw_int8.py scripts/infer_w2v_sc.py $SYS/model_int8.pt $SYS/lm.bin $FW/model_int8.pt $FW/sel.json data/Test.csv data/SampleSubmission.csv official/syllabify.py; do [ -s $f ] || { echo ABSENT $f; exit 1; }; done
[ "$(sha256sum $SYS/lm.bin | cut -c1-64)" = "$(sha256sum lm/FULLJ_5.bin | cut -c1-64)" ] || { echo LM_PAS_FULLJ; exit 1; }
sha256sum -c $FW.sha256 || { echo SHA_FW_KO; exit 1; }
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ $F -ge 3 ] || { echo DISQUE_INSUFFISANT; exit 1; }
mkdir -p $OUT/shards
sha256sum sub_*/submission.csv > $OUT/subs_existantes_sha256.txt
echo SEL $(cat $FW/sel.json)
echo DEBUT $(date -u +%H:%M:%S)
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
pids=()
for j in $(seq 0 $((N-1))); do
  MALLOC_ARENA_MAX=2 taskset -c $j python -I scripts/infer_union.py --csv $OUT/shards/in_$j.csv --root data --output $OUT/shards/out_$j.csv --stats $OUT/shards/stats_$j.json --weights $SYS --fw $FW > $OUT/shards/log_$j.txt 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait $p || rc=1; done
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
for ref in ('sub_jml_avg3h_xsel','sub_w2vclean_xsel'):
    k={r['id']:r['transcription'] for r in csv.DictReader(open('/workspace/zindi/'+ref+'/plain.csv',encoding='utf-8'))}
    print('differences_vs',ref,sum(1 for i in ids if k.get(i,'')!=hyp.get(i,'')),'sur',len(ids),flush=True)
PY
sha256sum -c $OUT/subs_existantes_sha256.txt | grep -v ': OK'; echo SUBS_EXISTANTES_VERIFIEES
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
sha256sum $OUT/submission.csv $OUT/plain.csv
df -h /workspace | tail -n 1
echo FIN_TOUT $(date -u +%H:%M:%S)
