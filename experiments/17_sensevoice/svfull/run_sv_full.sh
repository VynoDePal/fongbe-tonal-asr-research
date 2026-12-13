#!/bin/bash
# SenseVoiceSmall affine (train_sv.py) : 50 000 pas au plus, meme calendrier que w2vsy (encodeur gele 500 pas, echauffement 500,
# plateau patience 3, decroissance sur 5000 pas, au moins 15 000 pas), evaluation tous les 1000 pas. Relancable (runs/sv/state.pt).
# Puis comparaison a pas egal, log-probabilites de validation GPU et INT8 CPU, glouton + KenLM AJ_5 + bootstrap face a a3h,
# et SenseVoice INT8 comme verificateur a la place de XLS-R dans a3h (meme N-best a3h + AJ_5), bootstrap apparie face a a3h + XLS-R.
# Aucune soumission ni aucun systeme existant modifie.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_sv; OUT=runs/sv; SVQ=system_svfon_int8
ps -eo args | grep -E '^(python|torchrun|/opt/conda/bin/python)' | grep -q . && { echo PROCESSUS_ACTIF; exit 1; }
[ -e $OUT ] && [ ! -e $OUT/state.pt ] && { echo DEJA_PRESENT_SANS_ETAT; exit 1; }
for f in train_sv.py sv_fon.py sv_int8.py sv_enc.py dump_val_sv.py compare_sv.py greedy_boot.py eval_lm_boot.py sel_avg70_v.py cmp_align.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
[ -s model/SenseVoiceSmall/model.pt ] && [ -s diag_avgsc/nb_avgsc3h.pkl ] && [ -s diag_avgsc/sel_avgsc3h.pkl ] && [ -s lm/val_logprobs_avgsc3h.pkl ] && [ -s lm/val_logprobs_xlsr_ext_int8.pkl ] && [ -s lm/val_logprobs_w2vsc.pkl ] || { echo ENTREES_ABSENTES; exit 1; }
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ "$F" -ge 6 ] || [ -e $OUT/state.pt ] || { echo DISQUE_INSUFFISANT; exit 1; }
mkdir -p $O logs
[ -s $O/inputs_sha256.txt ] || sha256sum model/SenseVoiceSmall/model.pt diag_sylh/syl_vocab.json diag_unc/full/sel/train_lam12_m2.csv diag_jmlpl/extra_jml_pl.csv diag_avgsc/nb_avgsc3h.pkl diag_avgsc/sel_avgsc3h.pkl > $O/inputs_sha256.txt
echo DEBUT $(date -u +%H:%M:%S)
COMMON="--max-sec 90 --max-utt 30 --extra-labels diag_unc/full/sel/train_lam12_m2.csv --extra-csv diag_jmlpl/extra_jml_pl.csv --syl-taps 12,35,58 --syl-weight 0.15 --syl-vocab diag_sylh/syl_vocab.json --enc-lr 5e-5 --head-lr 5e-4 --syl-lr 5e-4 --seed 20261204"
torchrun --standalone --nproc_per_node 2 scripts/train_sv.py --out $OUT --steps 50000 --freeze-steps 500 --warmup 500 --eval-every 1000 --log-every 100 --workers 6 --plateau --patience 3 --decay-steps 5000 --min-steps 15000 --resume $COMMON >> logs/sv.log 2>&1 || { echo TRAIN_KO; grep -v -i warn logs/sv.log | tail -n 30; exit 1; }
grep -E 'EVAL|stagnation|arret|FIN|reprise' logs/sv.log | cut -c1-300
echo FIN_TRAIN $(date -u +%H:%M:%S)
python3 -I scripts/compare_sv.py > logs/sv_compare.log 2>&1; cat logs/sv_compare.log
[ -s lm/val_logprobs_svfon.pkl ] || CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_sv.py gpu $OUT/best.pt lm/val_logprobs_svfon.pkl > logs/dump_val_svfon.log 2>&1 || { echo DUMP_KO; tail -n 20 logs/dump_val_svfon.log; exit 1; }
[ -e $SVQ ] || CUDA_VISIBLE_DEVICES= python -I scripts/dump_val_sv.py export $OUT/best.pt $SVQ > logs/svfon_export.log 2>&1 || { echo EXPORT_KO; grep -v -i warn logs/svfon_export.log | tail -n 20; exit 1; }
grep -E 'EXPORT|TAILLE' logs/svfon_export.log
[ -s lm/val_logprobs_svfon_int8.pkl ] || CUDA_VISIBLE_DEVICES= taskset -c 0-11 python -I scripts/dump_val_sv.py int8 $SVQ lm/val_logprobs_svfon_int8.pkl 12 > logs/dump_val_svfon_int8.log 2>&1 || { echo DUMP_INT8_KO; grep -v -i warn logs/dump_val_svfon_int8.log | tail -n 20; exit 1; }
echo FIN_DUMP $(date -u +%H:%M:%S)
python3 -I scripts/greedy_boot.py a3h a3h=lm/val_logprobs_avgsc3h.pkl sc=lm/val_logprobs_w2vsc.pkl xl=lm/val_logprobs_xlsr_ext_int8.pkl sv=lm/val_logprobs_svfon.pkl svq=lm/val_logprobs_svfon_int8.pkl $O/greedy_vs_a3h.json > logs/sv_greedy.log 2>&1 || { echo GREEDY_KO; tail -n 20 logs/sv_greedy.log; exit 1; }
grep GLOUTON logs/sv_greedy.log | cut -c1-900
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models a3h=lm/val_logprobs_avgsc3h.pkl,xl=lm/val_logprobs_xlsr_ext_int8.pkl,svq=lm/val_logprobs_svfon_int8.pkl --ref a3h --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --procs 14 --out $O/eval_AJ5_vs_a3h.json > logs/sv_eval.log 2>&1 || { echo EVAL_KO; tail -n 20 logs/sv_eval.log; exit 1; }
grep -E '^RES|FIN_EVAL' logs/sv_eval.log | cut -c1-1500
taskset -c 0-13 python -I scripts/sel_avg70_v.py --nb diag_avgsc/nb_avgsc3h.pkl --lp lm/val_logprobs_svfon_int8.pkl --rtf-kd 0.10 --out $O/sel_a3h_sv.json --dump $O/sel_a3h_sv.pkl --procs 12 > logs/sv_sel.log 2>&1 || { echo SEL_KO; tail -n 20 logs/sv_sel.log; exit 1; }
grep -E '^TAB|^CHOIX|^HASARD|^SYSTEMES' logs/sv_sel.log | cut -c1-1200
python -I scripts/cmp_align.py diag_avgsc/sel_avgsc3h.pkl $O/sel_a3h_sv.pkl $O/cmp_a3h_sv-vs-a3h_xlsr.json > logs/sv_cmp.log 2>&1
echo CMP a3h+SV vs a3h+XLS-R; grep RESUME logs/sv_cmp.log | cut -c1-3000
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)
