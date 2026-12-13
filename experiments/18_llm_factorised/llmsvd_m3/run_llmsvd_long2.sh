#!/bin/bash
# Prolongement du LLM factorise depuis runs/llmsvd_long/state.pt (pas 20000, modele + optimiseur) : 20 000 pas aux taux du pas 19 000
# de l'entrainement precedent (encodeur 7.5e-6, decodeur 2.5e-5, couches nouvelles 1.25e-4), constants apres 200 pas d'echauffement.
# Arret anticipe : 3 evaluations sans gain apres le pas 4000 -> decroissance sur 4000 pas (sinon a partir du pas 16000). Relancable.
# Puis comparaison a pas cumule, export INT8, variantes CPU sur val_check et mesure officielle de frugalite. Aucune soumission modifiee.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_llmsvd2; OUT=runs/llmsvd_long2; SYS=system_llmsvd2_int8_final; V=diag_llmsvd2/var
ps -eo args | grep -E '^(python|torchrun|/opt/conda/bin/python|/workspace/omni-venv/bin/python)' | grep -q . && { echo PROCESSUS_ACTIF; exit 1; }
[ -e $OUT ] && [ ! -e $OUT/state.pt ] && { echo DEJA_PRESENT_SANS_ETAT; exit 1; }
for f in train_llmsvd_long.py patch_train_llm2.py llmsvd_model.py ctc_model.py export_llmsvd.py infer_llmsvd.py infer_llmsvd2.py llmsvd_fast.py llmsvd_variant.py llmsvd2_var_analyse.py compare_llmsvd2.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
[ -s runs/llmsvd_long/state.pt ] && [ -s runs/llmsvd/init.pt ] && [ -s diag_unc/full/sel/train_lam12_m2.csv ] && [ -s diag_jmlpl/extra_jml_pl.csv ] || { echo ENTREES_ABSENTES; exit 1; }
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ $F -ge 8 ] || [ -e $OUT/state.pt ] || { echo DISQUE_INSUFFISANT; exit 1; }
mkdir -p $O logs
[ -e scripts/train_llmsvd_long2.py ] || python3 -I scripts/patch_train_llm2.py || { echo PATCH_KO; exit 1; }
[ -s $O/inputs_sha256.txt ] || sha256sum runs/llmsvd_long/state.pt runs/llmsvd_long/best.pt runs/llmsvd/init.pt diag_unc/full/sel/train_lam12_m2.csv diag_jmlpl/extra_jml_pl.csv > $O/inputs_sha256.txt
echo DEBUT $(date -u +%H:%M:%S)
COMMON="--init runs/llmsvd/init.pt --init-state runs/llmsvd_long/state.pt --resume --extra-labels diag_unc/full/sel/train_lam12_m2.csv --extra-csv diag_jmlpl/extra_jml_pl.csv --max-sec 60 --max-utt 30 --enc-lr 7.5e-6 --dec-lr 2.5e-5 --new-lr 1.25e-4 --seed 20261208 --ckpt 1"
if [ ! -e $OUT/state.pt ]; then
  [ -e runs/llmsvd2_dry ] && { echo DRY_DEJA_PRESENT; exit 1; }
  torchrun --standalone --nproc_per_node 2 scripts/train_llmsvd_long2.py --out runs/llmsvd2_dry --steps 10 --freeze-steps 0 --warmup 5 --eval-every 10 --eval-limit 8 --log-every 2 --workers 4 $COMMON > logs/llmsvd2_dry.log 2>&1 || { echo DRY_KO; grep -v -i warn logs/llmsvd2_dry.log | tail -n 30; exit 1; }
  grep -E 'init etat|parametres|pas (1|5|10) |EVAL|ALIGN|FIN' logs/llmsvd2_dry.log | cut -c1-400
  python3 -I -c "import re,sys;t=open('logs/llmsvd2_dry.log').read();m=re.findall(r'EVAL pas 10 general .{2}score.{3}([0-9.]+)',t);print('SCORE_DRY',m);sys.exit(0 if 'init etat' in t and m and float(m[0])<0.4 else 1)" || { echo INIT_NON_VERIFIEE; exit 1; }
  rm -rf runs/llmsvd2_dry; echo DRY_OK $(date -u +%H:%M:%S)
fi
torchrun --standalone --nproc_per_node 2 scripts/train_llmsvd_long2.py --out $OUT --steps 20000 --freeze-steps 0 --warmup 200 --eval-every 1000 --log-every 100 --workers 6 --plateau --patience 3 --decay-steps 4000 --min-steps 4000 $COMMON >> logs/llmsvd_long2.log 2>&1 || { echo TRAIN_KO; grep -v -i warn logs/llmsvd_long2.log | tail -n 30; exit 1; }
grep -E 'EVAL|stagnation|arret|FIN|init etat|reprise' logs/llmsvd_long2.log | cut -c1-300
echo FIN_TRAIN $(date -u +%H:%M:%S)
python3 -I scripts/compare_llmsvd2.py > logs/llmsvd2_compare.log 2>&1; cat logs/llmsvd2_compare.log
[ -e $SYS ] || CUDA_VISIBLE_DEVICES= EXPORT_THREADS=4 python -I scripts/export_llmsvd.py $OUT/best.pt $SYS > logs/llmsvd2_export.log 2>&1 || { echo EXPORT_KO; grep -v -i warn logs/llmsvd2_export.log | tail -n 20; exit 1; }
grep -E '^(EXPORT|ACCORD|TAILLE)' logs/llmsvd2_export.log | cut -c1-300
mkdir -p $V
python3 -I -c "import csv;r=list(csv.DictReader(open('val_check.csv',encoding='utf-8-sig')));f=list(r[0].keys())
for k in range(2):
  w=csv.DictWriter(open('$V/in.%d.csv'%k,'w',encoding='utf-8',newline=''),fieldnames=f);w.writeheader();[w.writerow(x) for x in r[k::2]]"
c=0
for v in fp32 int8 int8_mineos int8_noout_mineos; do for k in 0 1; do
  CUDA_VISIBLE_DEVICES= taskset -c $c python -I scripts/llmsvd_variant.py --variant $v --csv $V/in.$k.csv --root data --out $V/out.$v.$k.csv --stats $V/stats.$v.$k.json --sys $SYS --ckpt $OUT/best.pt > $V/log.$v.$k.txt 2>&1 &
  c=$((c+1))
done; done
wait
python3 -I scripts/llmsvd2_var_analyse.py $V
echo MESURE_OFFICIELLE $(date -u +%H:%M:%S)
CUDA_VISIBLE_DEVICES= taskset -c 7 python -I official/measure_frugality.py --weights $SYS --command "python -I scripts/infer_llmsvd2.py --csv {csv} --root {root} --output {output} --weights $SYS" --csv val_check.csv --root data --report $O/frugal_final.json --allow-network > logs/llmsvd2_frugal.log 2>&1; echo CODE_MESURE $?
python3 -I -c "import json,sys;d=json.load(open(sys.argv[1]));print('MESURE',json.dumps(dict(taille_Mo=round(d['size_bytes']/1e6,1),RTF=d['RTF'],memoire_Go=round(d['peak_memory_bytes']/1e9,3),verdict=d['verdict'],score=d.get('score'))))" $O/frugal_final.json || echo RAPPORT_ABSENT
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)
