#!/bin/bash
# Systeme avg70 INT8 + KenLM FULL_5 (meme construction que system_w2v_full) : modele et config de system_w2vavg70,
# lm.bin = lm/FULL_5.bin, unigrams = lm/FULL.unigrams.txt, alpha 0.5 beta 0.5 faisceau 32. Puis essai sur 3 clips.
set -euo pipefail
cd /workspace/zindi
export PYTHONUNBUFFERED=1
D=system_w2vavg70_full
test -e $D && { echo DEJA_PRESENT; exit 1; }
mkdir -p $D
cp system_w2vavg70/model_int8.pt system_w2vavg70/config.json system_w2vavg70/preprocessor_config.json system_w2vavg70/vocab.json $D/
cp lm/FULL_5.bin $D/lm.bin
cp lm/FULL.unigrams.txt $D/unigrams.txt
echo '{"kenlm": "lm.bin", "unigrams": "unigrams.txt", "alpha": 0.5, "beta": 0.5, "beam": 32}' > $D/lm.json
echo == fichiers; ls -la $D
echo == controles
cmp system_w2vavg70/model_int8.pt $D/model_int8.pt && echo MODELE_IDENTIQUE_AVG70
cmp system_w2v_full/model_int8.pt $D/model_int8.pt >/dev/null 2>&1 && echo ATTENTION_MODELE_EGAL_ANCIEN || echo MODELE_DIFFERENT_DE_W2V_FULL
cmp system_w2v_full/lm.bin $D/lm.bin && echo LM_IDENTIQUE_W2V_FULL
cmp system_w2v_full/unigrams.txt $D/unigrams.txt && echo UNIGRAMS_IDENTIQUES_W2V_FULL
cmp system_w2v_full/config.json $D/config.json && echo CONFIG_IDENTIQUE
cmp system_w2v_full/vocab.json $D/vocab.json && echo VOCAB_IDENTIQUE
diff <(python3 -c "import json;print(json.load(open('system_w2v_full/lm.json')))") <(python3 -c "import json;print(json.load(open('$D/lm.json')))") && echo LMJSON_IDENTIQUE
python3 -I -c "import os;f=lambda d:sum(os.path.getsize(os.path.join(r,x)) for r,_,fs in os.walk(d) for x in fs);a=f('$D');b=f('system_kd_sel');print('taille avg70_full %.1f Mo, kd_sel %.1f Mo, total %.1f Mo (limite 1000)'%(a/1e6,b/1e6,(a+b)/1e6))"
sha256sum $D/model_int8.pt > $D.sha256
echo == essai 3 clips
head -4 val_check.csv > diag_unc/avg70_full_smoke_in.csv
python -I scripts/infer_sel.py --csv diag_unc/avg70_full_smoke_in.csv --root data --output diag_unc/avg70_full_smoke_out.csv --base-output diag_unc/avg70_full_smoke_base.csv --stats diag_unc/avg70_full_smoke_stats.json --weights $D --kd system_kd_sel > logs/avg70_full_smoke.log 2>&1 || { echo SMOKE_KO; tail -20 logs/avg70_full_smoke.log; exit 1; }
python -I - <<'PY'
import csv,sys,json
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import tokens,_distance
ref={r['id']:r['transcription'] for r in csv.DictReader(open(S+'/diag_unc/avg70_full_smoke_in.csv',encoding='utf-8-sig'))}
out={r['id']:r['transcription'] for r in csv.DictReader(open(S+'/diag_unc/avg70_full_smoke_out.csv',encoding='utf-8'))}
print('lignes',len(out),'/',len(ref),'vides',sum(1 for v in out.values() if not v.strip()))
for i in ref:
    R=tokens(ref[i],False); print(i,'erreur syllabes %.3f'%(_distance(R,tokens(out.get(i,''),False))/max(1,len(R))))
print('stats',json.load(open(S+'/diag_unc/avg70_full_smoke_stats.json')))
PY
echo FIN_BUILD
