#!/bin/bash
# Archives JML 006 et 007 (clips absents de Zindi) : telechargement isole, SHA256, extraction, comparaison des empreintes audio.
set -u
D=/workspace/ext/jml/tar67; X=/workspace/ext/jml/x67
mkdir -p $D $X
for n in 006 007; do
  f=audio_transcribed_$n.tar
  cd $D && curl -sfL --retry 3 -o $f https://huggingface.co/datasets/JaimeMaLangue/JML-fon-speech-v1/resolve/main/$f || { echo DL_KO $f; exit 1; }
  E=$(grep " $f\$" /workspace/ext/jml/SHA256SUMS | awk '{print $1}'); [ -z "$E" ] && E=$(grep $f /workspace/ext/jml/SHA256SUMS | awk '{print $1}')
  G=$(sha256sum $D/$f | awk '{print $1}')
  [ "$E" = "$G" ] && echo SHA_OK $f || { echo SHA_KO $f; exit 1; }
  tar -xf $D/$f -C $X --no-same-owner --no-same-permissions || { echo TAR_KO $f; exit 1; }
done
find $X -name '*.wav' | wc -l | awk '{print "wav_extraits", $1}'
cd /workspace/zindi && taskset -c 0-7 python3 -I scripts/jml_hash.py $X /workspace/ext/jml/transcribed.csv
df -h /workspace | tail -n 1
echo FIN_TOUT
