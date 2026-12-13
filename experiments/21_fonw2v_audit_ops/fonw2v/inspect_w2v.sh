#!/bin/bash
# Audit FonW2V : lecture seule du code fairseq2 wav2vec2 + telechargement du checkpoint dans un dossier dedie.
PY=/workspace/omni-venv/bin/python
SP=$($PY -I -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')
W=$SP/fairseq2/models/wav2vec2
D=/workspace/fonw2v_audit/ckpt
mkdir -p /workspace/fonw2v_audit
if [ ! -e $D ]; then mkdir $D; (cd $D && setsid nohup curl -fsSL -o omniASR-W2V-300M.pt https://dl.fbaipublicfiles.com/mms/omniASR-W2V-300M.pt > ../dl.log 2>&1 < /dev/null &); echo DL_LANCE; fi
echo =====CONFIG; grep -n -E 'def large_lv60k|def base|class Wav2Vec2Config|class Wav2Vec2EncoderConfig|: (int|float|bool|str|tuple)|=' $W/config.py | sed -n 1,200p
echo =====MODEL_LOSS; grep -n -E 'def |loss|logit_temp|diversity|penalty|num_distractors|negative|contrastive|feature_penalty|l2' $W/model.py | head -120
echo =====VQ; grep -n -E 'class |def |temperature|num_codebooks|num_codebook_entries|perplexity|gumbel|weight_proj|entries' $W/vector_quantizer.py | head -80
echo =====MASKER; grep -n -E 'class |def |max_temporal|temporal_mask|spatial|min_num|span' $W/masker.py | head -40
echo =====FACTORY; grep -n -E 'def |quantizer|final_proj|project_q|mask' $W/factory.py | head -60
echo =====FSDP_AC; head -40 $W/fsdp.py; head -30 $W/ac.py
echo =====RECIPE_SSL
find / -path /proc -prune -o ( -ipath '*wav2vec2*' -ipath '*ssl*' -name '*.py' ) -print 2>/dev/null | grep -v __pycache__ | head
find / -path /proc -prune -o -ipath '*recipes*wav2vec2*' -print 2>/dev/null | head
$PY -I -m pip show fairseq2 2>/dev/null | grep -E 'Version|Location|Home'
sleep 20; ls -la $D; cat /workspace/fonw2v_audit/dl.log
