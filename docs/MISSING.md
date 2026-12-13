# Code manquant

L'instance de calcul Vast.ai a été supprimée le 11 décembre 2026. Le code de ce dépôt vient de trois sources : le
dépôt Git du projet, les copies locales, et l'historique des sessions de travail. Les éléments suivants n'ont pas pu
être récupérés ; ils sont décrits ici pour que la démarche reste lisible.

Les chemins indiqués sont relatifs au dossier `experiments/`.

## Scripts d'entraînement de base

Ces scripts existaient sur l'instance ; seules leurs modifications (`patch_*.py`) et leurs lanceurs (`run_*.sh`) sont présents.

| Script absent | Rôle | Remplacement |
|---|---|---|
| `train_w2vbert_jml.py` | reprise de w2v-BERT avec les clips JML | dérivé de `01_core…/train_w2vbert.py` + `08_jml_external_data/jmlrun/patch_jml_w2v.py` |
| `train_w2vbert_lab.py` | reprise avec étiquettes corrigées des incertaines | `03_uncertain_relabel_avg70/patch_lab_w2v.py` |
| `train_w2vbert_sc.py`, `train_w2vbert_sc2.py` | InterCTC + Self-Conditioned CTC | `10_…/w2vsc/patch_train_sc.py`, `scctc.py`, `sc2/patch_train_sc2.py` |
| `train_w2vbert_sch.py`, `train_w2vbert_sy2.py` | variante syllabes + caractères | `10_…/sylh/patch_train_sch.py`, `scctc_h.py`, `16_…/w2vsy2/patch_train_sy2.py` |
| `train_xlsr_ext.py`, `train_xlsr_jml.py` | prolongement de XLS-R et reprise JML | `02_xlsr_verifier/xlsr/patch_xlsr_ext.py`, `08_…/xjml/patch_xlsr_jml.py` |
| `train_sv2.py`, `train_llmsvd_long2.py` | prolongements SenseVoice et LLM factorisé | patches `patch_train_sv2.py`, `patch_train_llm2.py` |

## Inférence et évaluation

| Script absent | Rôle | Remplacement |
|---|---|---|
| `infer_selx_sc.py`, `infer_w2v_sc.py` | inférence w2v-BERT SC-CTC INT8 + vérification XLS-R | version finale dans Hugging Face `VynoDePal/fongbe-tonal-asr-union/src/` ; base dans `02_xlsr_verifier/xlsr2/infer_selx.py` |
| `export_w2v_sc.py` | export INT8 du modèle SC-CTC | `01_core…/export_w2v.py` + `10_…/scx/patch_sc_infer.py` |
| `dump_val_logprobs_w2v.py`, `dump_val_logprobs_sc.py`, `dump_val_logprobs_sch.py` | probabilités CTC de validation | `01_core…/dump_val_logprobs.py` et patches `patch_dump_*.py` |
| `sel_avg70_v.py` | réglage de la vérification et bootstrap sur 1 000 / 2 590 clips | version antérieure `03_…/sel_avg70.py` |
| `unc_nbest.py`, `unc_dump_w2v.py`, `unc_dump_c1b.py`, `jml_unt_dump_*.py` | N-best et scores pour le réétiquetage et le pseudo-étiquetage | `09_…/jpl3h/jml_unt_dump_m.py`, `03_…` |
| `union_sel.py`, `fuse_lp.py` | premières versions de l'union | `22_nbest_union/fwu_r1` à `fwu_r5` |

## Autres éléments perdus

- Les checkpoints non publiés (`runs/`) et les dossiers de diagnostic `diag_*` ; leurs chiffres sont repris dans le
  rapport scientifique (annexe A).
- Les fichiers de la compétition (`measure_frugality.py`, `syllabify.py`, `score.py`, données) sont volontairement exclus.
- Trois expériences n'ont que leur verdict archivé : XLS-R 1B SC-CTC (chiffres détaillés), omniASR W2V 300M avec têtes
  dédiées (variante C), et l'union sur une plus grande part de l'audio.

