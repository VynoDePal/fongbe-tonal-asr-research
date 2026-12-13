---
language:
- fon
pipeline_tag: automatic-speech-recognition
library_name: pytorch
tags:
- automatic-speech-recognition
- fongbe
- fon
- tonal
- wav2vec2
- self-supervised
- ctc
- omnilingual-asr
---

# FonW2V-300M — wav2vec 2.0 adapté au fongbe

**FonW2V** est le modèle `omniASR_W2V_300M` de Meta (Omnilingual ASR, wav2vec 2.0, 317 M de paramètres) dont nous avons **poursuivi le pré-entraînement auto-supervisé sur environ 491 h d'audio fongbe**, puis affiné pour la reconnaissance tonale.

Le dépôt contient deux modèles :

| Dossier | Contenu | Usage |
|---|---|---|
| `ssl/` | Encodeur pré-entraîné (auto-supervisé, pas 5 000), sans tête de transcription | Point de départ pour vos propres affinages en fongbe |
| `ctc/` | Modèle affiné CTC (caractères + tons), avec Self-Conditioned CTC et tête auxiliaire de syllabes | Transcription, ou second modèle du système union |

La version INT8 de `ctc/` est le second modèle du système [VynoDePal/fongbe-tonal-asr-union](https://huggingface.co/VynoDePal/fongbe-tonal-asr-union) (0,068408 au classement public du [Frugal Tonal ASR Challenge for Fongbe](https://zindi.world/competitions/frugal-tonal-asr-challenge-for-fongbe)).

## 1. Pré-entraînement auto-supervisé (`ssl/`)

- **Départ** : `omniASR_W2V_300M` (24 couches Transformer, dimension 1 024).
- **Corpus** : environ 491 h d'audio fongbe (compétition Zindi et corpus J'aime Ma Langue), sans les voix de validation, sans le livre biblique réservé à la validation et sans l'audio de test.
- **Objectif** : perte contrastive de wav2vec 2.0, perte de diversité (poids 0,1), pénalité sur les caractéristiques (poids 10).
- **Optimisation** : 5 000 pas, AdamW, taux 2e-5, échauffement de 5 %, décroissance cosinus jusqu'à 10 % du taux, environ 0,32 h d'audio par pas, 2 GPU, BF16, audio brut non normalisé.

Les réglages et métriques sont dans `ssl/training_config.json` et `ssl/training_meta.json`. Les poids gardent le format de clés fairseq2 (`encoder_frontend.*`, `encoder.layers.*`, `quantizer.*`…).

**Effet mesuré** :

| Test | Modèle d'origine | FonW2V |
|---|---|---|
| Sonde linéaire de reconnaissance des tons (couche 16) | 0,784 | 0,836 |
| Affinage CTC court de 3 000 pas, score glouton (plus bas = meilleur) | 0,304 | 0,253 |

Avec la même recette d'affinage complète, l'avance sur le modèle d'origine est nette au début puis se réduit à quelques millièmes de point.

## 2. Affinage CTC (`ctc/`)

- **Architecture** (`src/omni_sc.py`) : encodeur FonW2V + tête CTC de 36 symboles.
  - **Self-Conditioned CTC** aux couches 8 et 16 : prédictions intermédiaires (perte de poids 0,3) réinjectées dans le réseau.
  - **Tête de syllabes sans ton** (870 syllabes, `ctc/syl_vocab.json`) aux couches 4, 12 et 20, avec perte auxiliaire de poids 0,15 et réinjection. Elle aide l'encodeur à structurer les syllabes ; la sortie finale reste en caractères avec tons.
- **Entrée** : audio brut 16 kHz, **non normalisé**.
- **Données** : environ 359 h (compétition Zindi, `Train_uncertain` réétiqueté automatiquement, corpus J'aime Ma Langue).
- **Optimisation** : 43 000 pas (encodeur 5e-5, têtes 5e-4), taux constant puis décroissance linéaire sur 10 000 pas déclenchée par la stagnation de la validation ; finition de 4 000 pas à taux faible sur les données vérifiées.

**Résultats** (validation, métrique officielle, composite « général + 0,5 × religieux ») :

| Décodage | Score |
|---|---|
| Glouton | 0,1434 |
| Faisceau + KenLM (clips d'évaluation) | 0,1303 |
| Second modèle du système union | 0,1187 |

Seul, FonW2V est moins bon que notre w2v-BERT 2.0. Il se trompe sur des passages différents, ce qui le rend utile dans l'union.

## Utilisation

### Transcrire avec `ctc/` (décodage glouton)

```python
import json, sys, unicodedata
import torch, soundfile as sf
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

d = snapshot_download("VynoDePal/fonw2v-300m")
sys.path.insert(0, d + "/src")
from omni_sc import OmniSC

c = json.load(open(d + "/ctc/omni_sc_config.json"))
model = OmniSC(c["n_vocab"], c["n_syl"], taps=c["taps"], syl_taps=c["syl_taps"],
               char_head=c["char_head"], cond=c["cond"], drop=0.0, mask_prob=0.0)
model.load_state_dict(load_file(d + "/ctc/model.safetensors"))
model.eval()
vocab = json.load(open(d + "/ctc/vocab.json", encoding="utf-8"))

wav, sr = sf.read("audio.wav", dtype="float32")   # mono, 16 kHz, sans normalisation
w = torch.from_numpy(wav)[None]
with torch.inference_mode():
    logits, n_frames = model(w, torch.tensor([w.shape[1]]))
ids = logits[0, : int(n_frames[0])].argmax(-1).tolist()

chars, prev = [], -1
for i in ids:
    if i != prev and i != 0:
        chars.append(vocab[i])
    prev = i
print(unicodedata.normalize("NFC", " ".join("".join(chars).split())))
```

### Partir de l'encodeur pré-entraîné (`ssl/`)

```python
import sys
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

d = snapshot_download("VynoDePal/fonw2v-300m")
sys.path.insert(0, d + "/src")
from ctc_model import CTCModel

model = CTCModel(vocab=36)                      # nouvelle tête CTC, à entraîner
model.load_meta(load_file(d + "/ssl/model.safetensors"))
```

`load_meta` copie l'extracteur convolutif, l'encodeur positionnel et les 24 couches ; la tête CTC reste à entraîner. Pour une meilleure correspondance avec le pré-entraînement, donnez l'audio **brut**, sans normalisation.

## Limites

- Évalué seulement sur les données de la compétition (parole lue, lectures bibliques).
- Le gain du pré-entraînement se réduit fortement après un affinage long.
- Pas de ponctuation, de majuscules ni de chiffres.

## Licence et conditions

`omniASR_W2V_300M` provient du projet Omnilingual ASR de Meta ; ses conditions s'appliquent à ces poids dérivés. Les données d'entraînement proviennent de la compétition Zindi et du corpus J'aime Ma Langue, dont les conditions s'appliquent aussi. La licence de ces poids reste à préciser par l'auteur.

Auteur : [VynoDePal](https://huggingface.co/VynoDePal).

