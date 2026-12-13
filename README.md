# Fongbe Tonal ASR : code du Frugal Tonal ASR Challenge for Fongbe (Zindi)

Ce dépôt contient le code des expériences menées pour le *Frugal Tonal ASR Challenge for Fongbe* (Zindi, novembre et décembre 2026). L'objectif est de transcrire le fongbe (fɔ̀ngbè) **avec les tons**, hors ligne, sur un seul cœur CPU, avec au plus 1 000 Mo de poids et 2 Go de mémoire. Notre meilleur système obtient **0,068408** au classement public.

Le rapport scientifique [paper/rapport_scientifique_asr_fongbe.pdf](paper/rapport_scientifique_asr_fongbe.pdf) décrit chaque expérience, réussie ou non. Les dossiers suivent ses sections.

> Dépôt privé. Aucune donnée de la compétition (audio, transcriptions, identifiants de clips) n'y figure, conformément au règlement. Les scripts attendent ces données dans leurs chemins d'origine (`/workspace/zindi/data`).

## Organisation

Sauf mention contraire, les dossiers numérotés sont dans `experiments/`.

| Section du rapport | Dossier | Contenu |
|---|---|---|
| § 4.1 à 4.4 premiers modèles et N-best | `01_core_2026-11-25_to_29/` | OmniASR CTC 300M, professeur LLM et KD, tête syllabique, CTC 1B, w2v-BERT 2.0, Whisper medium, KenLM, export INT8, MWER, OTC, Mini-AED, Joint CTC/Attention, sondes, encodeur tonal |
| § 4.5 vérification sélective | `01_core…/ens_rescore.py`, `02_xlsr_verifier/` | vérification KD puis XLS-R INT8 des tranches incertaines |
| § 4.6 données incertaines et JML | `03_uncertain_relabel_avg70/`, `08_jml_external_data/`, `09_jml_pseudo_labels/` | réétiquetage guidé, moyenne de poids avg70, données JML, pseudo-étiquettes |
| § 4.4 pistes de sélection (suite) | `04_mwer_uncertain/`, `05_lightgbm_rerank/`, `06_transducer_head/`, `07_tone_oracle_dpo/`, `19_blank_penalty_mbr/` | MWER, reclasseur LightGBM, tête transducteur, oracle tonal et DPO, pénalité de blanc, MBR |
| § 4.7 InterCTC + Self-Conditioned CTC | `10_interctc_self_conditioned_ctc/`, `16_w2vbert_sc_syllables_50k/` | w2vsc, w2vsc2, w2vsc3, tête syllabes + caractères, moyenne a3h |
| § 4.3 modèles de langue | `11_kenlm_variants/` | variantes LAJU et LAJUP |
| § 4.8 finition | `20_clean_finetune/` | w2vclean sur les données vérifiées |
| § 4.9 compression | `12_distil_whisper_frugality/` à `15_omniasr_w2v300_sc_ctc/`, `17_sensevoice/`, `18_llm_factorised/` | distil-whisper, SVD, XLS-R 1B, omniASR W2V 300M, SenseVoice, LLM factorisé |
| § 4.10 FonW2V | `fonw2v/` (racine), `21_fonw2v_audit_ops/` | audit, corpus SSL, pré-entraînement wav2vec 2.0 en DDP, affinage CTC, INT8, sondes tonales |
| § 4.11 union des N-best | `22_nbest_union/` | choix dans l'union w2v-BERT + FonW2V (système final) |
| § 7 artefacts | `23_huggingface_publication/`, `reports/` (racine) | publication Hugging Face, rapports intermédiaires |
| outils | `24_misc/`, `99_ops/` | comptage des heures, démonstration, suivi et nettoyage de l'instance |

## Système final (0,068408)

Le code d'inférence complet et les poids INT8 sont sur Hugging Face, dans le dépôt privé `VynoDePal/fongbe-tonal-asr-union` (`transcribe.py`, `src/infer_union.py`, KenLM). Ici, la logique de choix est dans `experiments/22_nbest_union/`.

```
score(h) = logP_CTC_w2v(h) + 0,5 × logP_CTC_FonW2V(h) + 0,75 × LM(h) + 1,0 × nb_mots(h)
```

Frugalité mesurée par le script officiel : 965,3 Mo, RTF 0,903 sur un cœur CPU, 1,553 Go.

## Protocole commun

- Validation interne de 3 590 clips (voix jamais entendues + livre des Juges), dont 1 000 de réglage et 2 590 de test.
- Critère : score général + 0,5 × score religieux, avec la métrique officielle Zindi sur les syllabes.
- Comparaisons par bootstrap apparié (1 000 tirages) ; un gain n'est retenu que si l'IC95 exclut zéro.

## Provenance du code et limites

- `experiments/01_core_2026-11-25_to_29/` et `fonw2v/` viennent des copies locales du projet.
- Les dossiers `02_` à `24_` et `99_ops/` ont été **reconstitués** à partir de l'historique des sessions de travail, après la suppression de l'instance de calcul. Ce sont les versions envoyées sur l'instance ; quelques scripts modifiés directement sur l'instance n'ont pas pu être récupérés. Voir [docs/MISSING.md](docs/MISSING.md).
- Les adresses des serveurs ont été remplacées par `<VAST_HOST>` et `<GPU_HOST>` ; les transcriptions et identifiants de clips de validation ont été masqués.
- Environnement : Python 3.11, torch 2.8.0, transformers 5.14.1, pyctcdecode 0.5.0, kenlm 0.2.0 ; entraînement sur 2 × RTX 5060 Ti.

## Ressources externes

| Ressource | Licence | Usage |
|---|---|---|
| w2v-BERT 2.0 | MIT | système final |
| omniASR_W2V_300M (Meta) | Apache-2.0 | système final (FonW2V) |
| omniASR_CTC_300M_v2, omniASR_CTC_1B_v2, omniASR_LLM_300M_v2 (Meta) | Apache-2.0 | soumissions antérieures ou entraînement uniquement |
| XLS-R 300M | Apache-2.0 | vérificateur des soumissions antérieures |
| XLS-R 1B, Whisper medium | Apache-2.0, MIT | expériences non soumises |
| distil-large-v3.5, SenseVoiceSmall | MIT, licence du modèle FunASR | expériences non soumises |
| JML-fon-speech-v1 | CC-BY-4.0 | données d'entraînement et pseudo-étiquettes |
| KenLM, pyctcdecode | LGPL-2.1, Apache-2.0 | modèle de langue et décodage |

## Licence

Tous droits réservés pour l'instant ; la licence reste à préciser par l'auteur. Les modèles de base et les données gardent leurs propres licences et conditions.

Auteur : VynoDePal.
