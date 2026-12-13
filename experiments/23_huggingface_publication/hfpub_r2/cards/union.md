---
language:
- fon
pipeline_tag: automatic-speech-recognition
library_name: pytorch
base_model:
- facebook/w2v-bert-2.0
tags:
- automatic-speech-recognition
- fongbe
- fon
- tonal
- ctc
- kenlm
- int8
- cpu
- frugal
- benin
---

# Fongbe Tonal ASR — système union w2v-BERT 2.0 SC-CTC + FonW2V (CPU, INT8)

Système de reconnaissance automatique de la parole pour le **fongbe (fɔ̀ngbè)**. Il transcrit l'audio en texte **avec les tons** (ton haut `á`, ton bas `à`, ton montant `ǎ`) et l'alphabet fon (`ɖ`, `ɛ`, `ɔ`…). Il tourne entièrement sur **CPU, avec un seul thread**, avec moins de 1 Go de poids.

C'est le système de notre meilleure soumission au [Frugal Tonal ASR Challenge for Fongbe](https://zindi.world/competitions/frugal-tonal-asr-challenge-for-fongbe) (Zindi, décembre 2026) : **0,068408** sur le classement public (taux d'erreur syllabique pondéré, plus bas = meilleur).

## En bref

| | |
|---|---|
| Langue | Fongbe (`fon`), orthographe tonale des linguistes du projet J'aime Ma Langue |
| Entrée | Fichier audio (tout format lu par `soundfile`), converti en mono 16 kHz |
| Sortie | Texte Unicode NFC avec tons, en minuscules, sans ponctuation ni chiffres |
| Matériel | CPU, 1 seul thread (aucun GPU nécessaire) |
| Taille totale | 965 Mo : w2v-BERT INT8 585 Mo, FonW2V INT8 356 Mo, KenLM 23 Mo |
| Vitesse | RTF 0,90 sur 1 thread (1 h d'audio ≈ 54 min de calcul) |
| Mémoire | 1,55 Go au maximum |

## Démarrage rapide

```bash
pip install torch transformers pyctcdecode soundfile numpy huggingface_hub
pip install https://github.com/kpu/kenlm/archive/master.zip

hf download VynoDePal/fongbe-tonal-asr-union --local-dir fongbe-asr
cd fongbe-asr
python transcribe.py mon_audio.wav autre_audio.flac --output transcriptions.csv
```

`transcribe.py` accepte un ou plusieurs fichiers, à n'importe quelle fréquence d'échantillonnage et avec n'importe quel nombre de canaux. Il affiche `fichier<TAB>transcription` et, avec `--output`, écrit un CSV `file,transcription`. Le rééchantillonnage utilise `torchaudio` s'il est installé, sinon `scipy`.

Versions testées : Python 3.11, torch 2.8.0, transformers 5.14.1, pyctcdecode 0.5.0, kenlm 0.2.0, numpy 1.26.4, soundfile 0.14.0.

### Mode « lot » (format de la compétition)

```bash
python src/infer_union.py --csv entree.csv --root dossier_audio --output sortie.csv \
  --weights w2vclean --fw fonw2v --stats stats.json
```

`entree.csv` contient les colonnes `id,audio_path` ; les chemins sont relatifs à `--root` et les fichiers doivent être des WAV PCM 16 bits mono 16 kHz. `sortie.csv` contient `id,transcription`. Pour une soumission Zindi, passez ensuite chaque transcription dans la fonction officielle `syllabify()` fournie par les organisateurs.

## Comment ça marche

Le système combine deux modèles CTC entraînés différemment. Ils se trompent souvent sur des passages différents : sur notre validation, la meilleure hypothèse possible parmi les deux listes de 16 candidats a un taux d'erreur de 0,070, contre 0,085 pour un seul modèle. Le système exploite une partie de cet écart.

1. **Découpage.** L'audio est découpé en tranches de 20 s.
2. **Passe 1 — w2v-BERT 2.0 SC-CTC (INT8).** Chaque tranche est décodée en faisceau (largeur 32) avec un modèle de langue KenLM 5-gramme de mots (`alpha = 0,5`, `beta = 0,5`). On garde la meilleure hypothèse et l'écart de score entre les deux premières.
3. **Sélection des tranches incertaines.** Si cet écart est inférieur ou égal à 1,17, la tranche est jugée incertaine et on conserve jusqu'à 16 hypothèses distinctes. Cela concerne environ la moitié de l'audio.
4. **Passe 2 — FonW2V (INT8).** w2v-BERT est libéré de la mémoire, puis FonW2V décode les tranches incertaines avec le même KenLM et fournit jusqu'à 16 hypothèses de plus.
5. **Choix dans l'union des deux listes.** Chaque hypothèse `h` reçoit le score :

   `score(h) = logP_CTC_w2v(h) + 0,5 × logP_CTC_FonW2V(h) + 0,75 × LM(h) + 1,0 × nb_mots(h)`

   où `logP_CTC` est la probabilité CTC **exacte** de la transcription (somme sur tous les alignements), et `LM(h) = ln(10) × (score KenLM − 10 × nombre de mots hors vocabulaire)`. L'hypothèse de score maximal est retenue.
6. **Assemblage.** Les tranches sont recollées et le texte est normalisé en NFC.

Les réglages sont dans `w2vclean/lm.json` (KenLM) et `fonw2v/sel.json` (seuil, poids). Ils ont été choisis sur 1 000 clips de réglage, jamais sur les clips d'évaluation.

## Résultats

Métrique officielle : pour chaque énoncé, le taux d'erreur sur les syllabes (lettres **et** ton), pondéré par la racine du nombre de syllabes. Plus bas = meilleur.

| Système | Classement public Zindi | Validation (2 590 clips) | `val_check` (200 clips) |
|---|---|---|---|
| **Union w2v-BERT SC-CTC + FonW2V (ce dépôt)** | **0,068408** | **0,1187** | **0,0603** |
| Union a3h + FonW2V | 0,068860 | 0,1191 | 0,0650 |
| w2v-BERT SC-CTC + vérification XLS-R | 0,069236 | 0,1203 | 0,0607 |
| a3h + vérification XLS-R | 0,069647 | 0,1212 | 0,0628 |

La validation regroupe des voix jamais entendues pendant l'entraînement (colonne `recommended_validation` de `Train_reliable`) et le livre des Juges (`JDG`) pour la partie religieuse. Le score composite vaut « général + 0,5 × religieux ». Face au même w2v-BERT vérifié par XLS-R, l'union gagne 0,0016 point en validation (bootstrap apparié, p = 0,036).

## Frugalité

Mesures du script officiel `measure_frugality.py` de la compétition, sur 200 énoncés (26,8 min d'audio), 1 cœur CPU, réseau coupé :

| Critère | Mesure | Limite |
|---|---|---|
| Taille des poids | 965,3 Mo | ≤ 1 000 Mo |
| Facteur temps réel (RTF) | 0,903 (1 450 s pour 1 607 s d'audio) | ≤ 1 |
| Mémoire maximale | 1,553 Go | ≤ 2 Go |

La vitesse dépend du processeur. Sur une machine plus lente, le RTF peut dépasser 1.

## Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `transcribe.py` | Point d'entrée simple : convertit l'audio puis lance `src/infer_union.py` |
| `src/infer_union.py` | Inférence en deux passes décrite plus haut (entrée et sortie CSV) |
| `src/infer_w2v_sc.py` | Chargement de w2v-BERT INT8, attention optimisée, extraction des caractéristiques |
| `src/scctc.py` | InterCTC + Self-Conditioned CTC pour `Wav2Vec2BertForCTC` |
| `src/fw_int8.py`, `src/omni_sc.py`, `src/ctc_model.py` | Chargement et calcul de FonW2V |
| `w2vclean/model_int8.pt` | w2v-BERT 2.0 SC-CTC, couches linéaires quantifiées en INT8 dynamique |
| `w2vclean/config.json`, `preprocessor_config.json`, `vocab.json` | Configuration du modèle, extraction des caractéristiques (80 bandes Mel), alphabet CTC |
| `w2vclean/lm.bin`, `unigrams.txt`, `lm.json` | Modèle de langue KenLM 5-gramme, liste des mots connus, réglages du faisceau |
| `fonw2v/model_int8.pt`, `config.json`, `vocab.json` | FonW2V quantifié en INT8 dynamique et sa configuration |
| `fonw2v/sel.json` | Seuil d'incertitude et poids du score de l'union |

L'alphabet CTC compte 36 symboles : le blanc CTC, l'espace, les lettres latines, `ɔ ɖ ɛ` et les cinq diacritiques combinants (forme NFD), ce qui permet de noter chaque ton séparément de la voyelle.

## Les modèles

### w2v-BERT 2.0 SC-CTC (`w2vclean`)

- Base : [facebook/w2v-bert-2.0](https://huggingface.co/facebook/w2v-bert-2.0) (Conformer, 580 M de paramètres).
- Affinage CTC avec **InterCTC + Self-Conditioned CTC** : aux couches 8, 12, 16 et 20, la tête CTC produit une prédiction intermédiaire (perte auxiliaire de poids 0,3) qui est réinjectée dans la suite du réseau.
- Plusieurs entraînements prolongés, puis moyenne de poids de deux d'entre eux (modèle « a3h »).
- Finition courte de 4 000 pas à taux faible (encodeur 5e-6, tête 1,5e-5) sur les seules données vérifiées (`Train_reliable` et `Train_religious`).
- Poids FP32 : [VynoDePal/fongbe-w2v-bert-2.0-sc-ctc](https://huggingface.co/VynoDePal/fongbe-w2v-bert-2.0-sc-ctc).

### FonW2V (`fwft4`)

- Base : `omniASR_W2V_300M` de Meta (wav2vec 2.0, 317 M de paramètres), dont nous avons **poursuivi le pré-entraînement auto-supervisé** sur environ 491 h d'audio fongbe (5 000 pas).
- Affinage CTC avec Self-Conditioned CTC (couches 8 et 16) et une tête auxiliaire de **syllabes sans ton** (couches 4, 12 et 20), sur audio brut non normalisé : 43 000 pas, puis 4 000 pas à taux faible sur les données vérifiées.
- Poids FP32 et pré-entraînés : [VynoDePal/fonw2v-300m](https://huggingface.co/VynoDePal/fonw2v-300m).

### Modèle de langue

KenLM 5-gramme de mots (`lm.bin`), construit à partir des transcriptions d'entraînement et de validation fournies par la compétition et des transcriptions du corpus J'aime Ma Langue.

## Données d'entraînement

Environ **359 h** d'audio (154 224 énoncés) :

- **Zindi, `Train_reliable`** : transcriptions vérifiées par un second annotateur, sans les voix réservées à la validation.
- **Zindi, `Train_religious`** : lectures de la Bible par un seul lecteur, sans le livre des Juges réservé à la validation.
- **Zindi, `Train_uncertain`** : 44 541 énoncés dont les tons étaient incertains, réétiquetés **automatiquement** par nos modèles (aucune correction manuelle).
- **J'aime Ma Langue** ([JaimeMaLangue/JML-fon-speech-v1](https://huggingface.co/datasets/JaimeMaLangue/JML-fon-speech-v1)) : 46 677 énoncés, transcriptions fournies et pseudo-étiquettes automatiques filtrées par confiance.

## Limites

- Évalué uniquement sur les données de la compétition : surtout de la parole lue et des lectures bibliques. Les performances sur de la parole spontanée, bruitée ou téléphonique ne sont pas mesurées.
- Les erreurs restantes portent surtout sur les **tons**, en particulier la confusion entre ton haut et absence de ton.
- Les mots empruntés au français ou à l'anglais sont moins bien reconnus.
- Le système ne produit ni ponctuation, ni majuscules, ni chiffres.
- Les tranches de 20 s ne se chevauchent pas : un mot coupé à la frontière peut être mal reconnu.
- Il n'a pas été évalué pour un usage en production ; testez-le sur vos propres données.

## Licence et conditions d'utilisation

- [facebook/w2v-bert-2.0](https://huggingface.co/facebook/w2v-bert-2.0) est publié sous licence MIT.
- `omniASR_W2V_300M` provient du projet Omnilingual ASR de Meta ; ses conditions s'appliquent à FonW2V.
- Les modèles et le modèle de langue sont dérivés des données de la compétition Zindi et du corpus J'aime Ma Langue. Leurs conditions d'utilisation s'appliquent ; vérifiez-les avant tout usage commercial ou toute redistribution.
- La licence des poids publiés ici reste à préciser par l'auteur.

## Dépôts liés

- [VynoDePal/fongbe-w2v-bert-2.0-sc-ctc](https://huggingface.co/VynoDePal/fongbe-w2v-bert-2.0-sc-ctc) — poids FP32 du transcripteur principal.
- [VynoDePal/fonw2v-300m](https://huggingface.co/VynoDePal/fonw2v-300m) — FonW2V pré-entraîné et affiné.

Auteur : [VynoDePal](https://huggingface.co/VynoDePal).

