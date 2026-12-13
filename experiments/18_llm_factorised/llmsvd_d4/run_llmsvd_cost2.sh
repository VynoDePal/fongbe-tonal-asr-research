#!/bin/bash
# Etape 1 bis : comptage des jetons par tokenizer (omni, fon-tok v1.0, syllabes tonales) puis cout CPU (poids factices) des
# configurations restantes d'omniASR LLM 300M v2 factorise, 3 groupes sur des coeurs physiques distincts. Aucun fichier existant modifie.
cd /workspace/zindi
set -u
O=diag_llmsvd
ps -eo args | grep -E '^(python|torchrun|/opt/conda/bin/python)' | grep -q . && { echo PROCESSUS_ACTIF; exit 1; }
for f in tok_count.py llmsvd_cost2.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
( cd ext/fon_tok_v1 && sha256sum -c - ) <<'EOF' || { echo FON_TOK_SHA_KO; exit 1; }
f5d94fad30a2116ea36a98aa3c256f61e72017ffb696616dc46232c2c4a20472  fon_tok/__init__.py
3a79f8d5d33a8a58f1cb4d20d50412d25e348e2002db59f47dd2f5b93cba99ca  fon_tok/alphabet.py
41512d63dcaf207e73989b063066275c15f948e73b963440e0a5025e3cdeaba9  fon_tok/tokenizer.py
EOF
python3 -I -c 'import regex' || { echo REGEX_ABSENT; exit 1; }
test ! -e $O/tok_counts.json || { echo DEJA_PRESENT; exit 1; }
test ! -e $O/cost2.jsonl || { echo DEJA_PRESENT; exit 1; }
mkdir -p $O logs
C1=$(lscpu -p=CPU,CORE | grep -v '^#' | awk -F, '!s[$2]++{print $1}' | sed -n 2p)
C2=$(lscpu -p=CPU,CORE | grep -v '^#' | awk -F, '!s[$2]++{print $1}' | sed -n 3p)
C3=$(lscpu -p=CPU,CORE | grep -v '^#' | awk -F, '!s[$2]++{print $1}' | sed -n 4p)
echo COEURS $C1 $C2 $C3
echo DEBUT $(date -u +%H:%M:%S)
taskset -c $C1 python -I scripts/tok_count.py $O/tok_counts.json > logs/llmsvd_tokcount.log 2>&1 || { echo COUNT_KO; tail -n 20 logs/llmsvd_tokcount.log; exit 1; }
grep COMPTE logs/llmsvd_tokcount.log
echo FIN_COMPTE $(date -u +%H:%M:%S)
run() { taskset -c $1 python -I scripts/llmsvd_cost2.py --configs $2 --tok $3 --counts $O/tok_counts.json --clips 16 --out $O/cost2.jsonl > logs/llmsvd_cost2_$4.log 2>&1; echo CODE_$4 $?; }
run $C1 0.2:6:2,0.3:4:1,0.2:4:2 omni g1 &
run $C2 0.2:6:2,0.2:4:2,0.3:6:1 fontok_ton g2 &
run $C3 0.2:6:2,0.2:12:2,0.3:12:2 syl_ton g3 &
wait
grep -h -E '^(ENCODEUR|CONFIG)' logs/llmsvd_cost2_g*.log
for g in g1 g2 g3; do grep -q FIN logs/llmsvd_cost2_$g.log || { echo ECHEC $g; grep -v -i warn logs/llmsvd_cost2_$g.log | tail -n 15; }; done
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT $(date -u +%H:%M:%S)
