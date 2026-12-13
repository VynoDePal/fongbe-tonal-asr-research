#!/bin/bash
# Phase 2 FonW2V : inventaire JML et formats (lecture seule).
cd /workspace/zindi
echo =====ARBO_JML
du -sh /workspace/ext/jml 2>/dev/null; ls /workspace/ext/jml
for d in /workspace/ext/jml/*; do echo "## $d"; du -sh $d; find $d -maxdepth 3 -type d | head -8; find $d -type f -name '*.wav' | wc -l; find $d -type f ! -name '*.wav' | head -8; done
echo =====OVERLAP
python3 -I -c 'import json;o=json.load(open("diag_jmlpl/overlap.json"));print(json.dumps({k:v for k,v in o.items() if k!="pairs"},ensure_ascii=False)[:2500])'
wc -l diag_jmlpl/unt_candidates.csv diag_jmlpl/unt_exclus_recouvrement.txt diag_jml/jml_extra.csv
head -2 diag_jmlpl/unt_candidates.csv | cut -c1-200
ls scripts | grep -i overlap; grep -n -E 'corr|sha|fingerprint|mel|def ' scripts/jml_unt_overlap.py | head -30
echo =====FORMATS
python3 -I - <<'PY'
import soundfile as sf,glob,random,collections
for pat in ('/workspace/zindi/data/audio/train_reliable/*.wav','/workspace/zindi/data/audio/train_uncertain/*.wav','/workspace/zindi/data/audio/train_religious/*.wav','/workspace/ext/jml/x67/audio/transcribed/*.wav','/workspace/ext/jml/xu/audio/untranscribed/*.wav'):
    F=glob.glob(pat); random.Random(0).shuffle(F); c=collections.Counter(); d=[]
    for f in F[:300]:
        i=sf.info(f); c[(i.samplerate,i.channels,i.subtype)]+=1; d.append(i.duration)
    d.sort(); print(pat.split('/')[-2],'fichiers',len(F),'formats',dict(c),'dur_min %.1f med %.1f max %.1f'%(d[0],d[len(d)//2],d[-1]) if d else '')
PY
