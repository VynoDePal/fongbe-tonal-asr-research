#!/bin/bash
# Phase 2 FonW2V : inventaire en lecture seule (sources audio, formats, outils).
cd /workspace/zindi
df -h /workspace | tail -1; nproc; free -g | head -2
echo =====SCRIPTS_JML
for f in scripts/jml_unt_select.py scripts/jml_unt_dump_m.py scripts/run_jml_pl.sh scripts/run_jml_pl3h.sh; do echo "## $f"; grep -n -E 'csv|parquet|audio|path|test|dup|sha|overlap' $f | head -25; done
echo =====FICHIERS_JML
ls diag_jmlpl diag_jmlpl/* 2>/dev/null | head -40
ls -la diag_jmlpl3h/val diag_jmlpl3h/smoke 2>/dev/null | head
find / -path /proc -prune -o \( -iname '*jml*' -a \( -name '*.csv' -o -name '*.parquet' -o -name '*.tsv' -o -name '*.json' \) \) -print 2>/dev/null | grep -v -E '/proc/|site-packages' | head -40
echo =====CHEMINS_AUDIO_JML
head -3 diag_jml/jml_extra.csv | cut -d, -f1,2,4,5
head -3 diag_jmlpl3h/sel_A/labels_m2.csv | cut -d, -f1,2,4,5
echo =====ARBO_AUDIO
ls data/audio | head; du -sh data/audio/* 2>/dev/null | head -20
for d in /workspace/jml /workspace/JML /workspace/data /root/.cache/huggingface/datasets /workspace/zindi/jml /workspace/zindi/ext; do [ -e $d ] && { echo "## $d"; du -sh $d 2>/dev/null; ls $d | head -8; }; done
echo =====OUTILS
for P in python3 /workspace/omni-venv/bin/python; do echo "## $P"; $P -I -c 'import importlib
for m in ("soundfile","pyarrow","pandas","numpy","scipy","librosa","webrtcvad","silero_vad","torchaudio","yaml","pytest","tensorboard"):
    try:
        x=importlib.import_module(m); print(m,getattr(x,"__version__","ok"))
    except Exception as e: print(m,"ABSENT",type(e).__name__)'; done
which ffmpeg ffprobe sox 2>/dev/null
