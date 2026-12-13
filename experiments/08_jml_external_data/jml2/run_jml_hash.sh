#!/bin/bash
# Telechargement d'une archive audio JML dans un dossier isole, verification SHA256, extraction, comparaison des empreintes audio.
set -u
D=/workspace/ext/jml/tar0; X=/workspace/ext/jml/x0
mkdir -p $D $X
cd $D && curl -sfL --retry 3 -o audio_transcribed_000.tar https://huggingface.co/datasets/JaimeMaLangue/JML-fon-speech-v1/resolve/main/audio_transcribed_000.tar || { echo DL_KO; exit 1; }
ls -la $D
E=$(grep audio_transcribed_000.tar /workspace/ext/jml/SHA256SUMS | awk '{print $1}'); G=$(sha256sum $D/audio_transcribed_000.tar | awk '{print $1}')
[ "$E" = "$G" ] && echo SHA_OK || { echo SHA_KO $E $G; exit 1; }
tar -xf $D/audio_transcribed_000.tar -C $X --no-same-owner --no-same-permissions || { echo TAR_KO; exit 1; }
find $X -name '*.wav' | wc -l | awk '{print "wav_extraits", $1}'
cd /workspace/zindi && taskset -c 0-7 python3 -I scripts/jml_hash.py $X /workspace/ext/jml/transcribed.csv
echo FIN_TOUT
