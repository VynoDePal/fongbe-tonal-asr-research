#!/bin/bash
# FonW2V : livres bibliques (durees) et details d'API fairseq2 (lecture seule).
PY=/workspace/omni-venv/bin/python
python3 -I - <<'PY'
import csv,collections
h=collections.Counter(); n=collections.Counter()
for r in csv.DictReader(open('/workspace/zindi/data/Train_religious.csv',encoding='utf-8-sig')):
    h[r['book']]+=float(r['duration']); n[r['book']]+=1
for b,v in sorted(h.items(),key=lambda kv:kv[1]): print('LIVRE',b,'clips',n[b],'h %.2f'%(v/3600))
PY
SP=$($PY -I -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')
W=$SP/fairseq2/models/wav2vec2
echo =====VQ_OUT; sed -n 48,62p $W/vector_quantizer.py; grep -n -A12 'class GumbelWav2Vec2VectorQuantizerOutput' $W/vector_quantizer.py; sed -n 185,200p $W/vector_quantizer.py
echo =====OUTPUT; grep -n -B2 -A40 'class Wav2Vec2Output' $W/model.py | grep -n -E 'class|: ' | head -30
echo =====FRONTEND_MASK; sed -n 125,165p $W/model.py
echo =====AC; cat $SP/fairseq2/models/utils/ac.py | head -60
echo =====MASKFACTORY; grep -rn -A3 'def compute_row_mask' $SP/fairseq2/nn/utils/mask.py | head; grep -n 'training' $W/masker.py
