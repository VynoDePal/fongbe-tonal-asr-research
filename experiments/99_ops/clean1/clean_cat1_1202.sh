#!/bin/bash
# Suppression de la categorie 1 (2 decembre 2026) : restes d'experiences terminees.
# Garde-fous : aucun processus Python actif, aucune cible referencee par une liste d'empreintes, aucun lien dur.
cd /workspace/zindi || exit 1
LOG=logs/clean_cat1_20261202.log
echo "debut $(date -u)" > $LOG
if pgrep -f python > /dev/null; then echo PROCESSUS_ACTIF | tee -a $LOG; pgrep -af python | head; exit 1; fi
FILES="runs/dpo_D/ckpt_1000.pt runs/dpo_D/ckpt_2000.pt runs/dpo_C/ckpt_1000.pt runs/dpo_C/ckpt_2000.pt runs/whisper/last.pt runs/w2vc12/last.pt runs/xlsr/last.pt runs/xlsr_ext/last.pt runs/rnnt_A/ckpt_2000.pt runs/rnnt_B/ckpt_2000.pt diag_dpo/train_lp_0.pkl diag_dpo/train_lp_1.pkl lm/val_logprobs_xlsr_ext_int8.pkl.part lm/val_logprobs_w2v_mwer_smoke.pkl lm/val_logprobs_w2v_ctcc_smoke.pkl"
DIRS=$(ls -d runs/rdry* runs/ddry* 2>/dev/null)
SHAS=$(ls diag_omni/preserve_sha256.txt logs/*sha256*.txt diag_wnb/*sha*.txt diag_*/inputs_sha.txt 2>/dev/null)
echo "listes d'empreintes :" $SHAS | tee -a $LOG
awk '{p=$2; sub(/^[*]/,"",p); print p}' $SHAS | while read p; do realpath -m "$p"; done | sort -u > logs/clean_cat1_proteges.txt
echo "chemins proteges : $(wc -l < logs/clean_cat1_proteges.txt)" | tee -a $LOG
KO=0
for f in $FILES; do
  if [ ! -f "$f" ]; then echo "ABSENT $f" | tee -a $LOG; continue; fi
  rp=$(realpath "$f")
  if grep -qxF "$rp" logs/clean_cat1_proteges.txt; then echo "PROTEGE $f" | tee -a $LOG; KO=1; fi
  n=$(stat -c %h "$f"); if [ "$n" != 1 ]; then echo "LIEN_DUR $f $n" | tee -a $LOG; KO=1; fi
done
for d in $DIRS; do
  rp=$(realpath "$d")
  if grep -qF "$rp/" logs/clean_cat1_proteges.txt; then echo "PROTEGE_DANS $d" | tee -a $LOG; KO=1; fi
done
if [ $KO != 0 ]; then echo ARRET_GARDE_FOU | tee -a $LOG; exit 1; fi
echo GARDE_FOUS_OK | tee -a $LOG
df -B1 /workspace | tail -n 1 | awk '{print "libre_avant_octets", $4}' | tee -a $LOG
du -cb $FILES $DIRS 2>/dev/null | tail -n 1 | awk '{print "a_supprimer_octets", $1}' | tee -a $LOG
for f in $FILES; do if [ -f "$f" ]; then rm -- "$f" && echo "supprime $f" >> $LOG; fi; done
for d in $DIRS; do rm -r -- "$d" && echo "supprime $d/" >> $LOG; done
df -B1 /workspace | tail -n 1 | awk '{print "libre_apres_octets", $4}' | tee -a $LOG
df -h /workspace | tail -n 1 | tee -a $LOG
echo FIN_SUPPRESSION | tee -a $LOG
CHK="diag_omni/preserve_sha256.txt logs/mwer3_preserve_sha256.txt diag_wnb/whisper_best_sha.txt logs/xlsr_ext_best_sha256.txt logs/xlsr_best_sha256.txt"
CHK=$(ls $CHK 2>/dev/null)
echo "verification :" $CHK "($(cat $CHK | wc -l) fichiers)" | tee -a $LOG
sha256sum -c $CHK > logs/clean_cat1_sha.txt 2>&1
echo "sha_rc=$? ok=$(grep -c ': OK$' logs/clean_cat1_sha.txt) echecs=$(grep -vc ': OK$' logs/clean_cat1_sha.txt)" | tee -a $LOG
grep -v ': OK$' logs/clean_cat1_sha.txt | tee -a $LOG
ls sub_*/submission.csv | wc -l | awk '{print "soumissions_presentes", $1}' | tee -a $LOG
echo FIN_TOUT | tee -a $LOG
