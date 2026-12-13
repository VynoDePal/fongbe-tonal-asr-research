#!/bin/bash
# Archives JML non transcrites 000-011 : telechargement isole une par une, SHA256, controle des chemins, extraction, suppression de l'archive.
set -u
J=/workspace/ext/jml; D=$J/tar_unt; X=$J/xu
mkdir -p $D $X
for i in $(seq 0 11); do
  n=$(printf %03d $i); f=audio_untranscribed_$n.tar
  if [ -f $X/.ok_$n ]; then echo DEJA $f; continue; fi
  ok=0
  for t in 1 2 3; do
    curl -sfL --retry 3 -o $D/$f https://huggingface.co/datasets/JaimeMaLangue/JML-fon-speech-v1/resolve/main/$f || { echo DL_KO $f essai $t; sleep 20; continue; }
    E=$(awk -v f=$f '$2==f{print $1}' $J/SHA256SUMS); G=$(sha256sum $D/$f | awk '{print $1}')
    if [ -n "$E" ] && [ "$E" = "$G" ]; then ok=1; break; fi
    echo SHA_KO $f essai $t
  done
  [ $ok = 1 ] || { echo ECHEC $f; exit 1; }
  bad=$(tar -tf $D/$f | grep -cvE '^(\./)?audio/(untranscribed/(unt_[0-9]+\.wav)?)?$')
  [ "$bad" = 0 ] || { echo CHEMINS_INATTENDUS $f $bad; tar -tf $D/$f | head -n 3; exit 1; }
  nb=$(tar -tf $D/$f | grep -c '\.wav$')
  tar -xf $D/$f -C $X --no-same-owner --no-same-permissions || { echo TAR_KO $f; exit 1; }
  rm -f $D/$f; touch $X/.ok_$n
  echo SHA_OK $f wav $nb libre $(df -h /workspace | awk 'NR==2{print $4}') $(date -u +%H:%M:%S)
done
find $X -name '*.wav' | wc -l | awk '{print "wav_extraits", $1}'
echo FIN_FETCH
