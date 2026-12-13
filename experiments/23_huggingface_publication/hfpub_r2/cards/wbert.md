---
language:
- fon
pipeline_tag: automatic-speech-recognition
library_name: transformers
base_model:
- facebook/w2v-bert-2.0
tags:
- automatic-speech-recognition
- fongbe
- fon
- tonal
- ctc
- w2v-bert
- interctc
- self-conditioned-ctc
---

# w2v-BERT 2.0 SC-CTC pour le fongbe tonal (poids FP32)

Modèle CTC de reconnaissance de la parole pour le **fongbe**, qui écrit les **tons**. C'est le transcripteur principal du système [VynoDePal/fongbe-tonal-asr-union](https://huggingface.co/VynoDePal/fongbe-tonal-asr-union), notre meilleure soumission au [Frugal Tonal ASR Challenge for Fongbe](https://zindi.world/competitions/frugal-tonal-asr-challenge-for-fongbe) (Zindi, 0,068408 au classement public).

Ce dépôt contient les **poids en pleine précision** (safetensors, 2,3 Go), utiles pour poursuivre l'entraînement, distiller ou quantifier autrement. Pour transcrire de l'audio sur CPU avec les meilleurs résultats, utilisez plutôt le système complet.

## Architecture

| | |
|---|---|
| Base | [facebook/w2v-bert-2.0](https://huggingface.co/facebook/w2v-bert-2.0), Conformer 24 couches, dimension 1 024 |
| Paramètres | 580,6 M |
| Entrée | Caractéristiques Mel 80 bandes (`SeamlessM4TFeatureExtractor`), audio mono 16 kHz |
| Sortie | CTC sur 36 symboles (`vocab.json`) |
| Spécificité | InterCTC + Self-Conditioned CTC aux couches 8, 12, 16 et 20 (`src/scctc.py`) |

**InterCTC + Self-Conditioned CTC.** Après les couches 8, 12, 16 et 20, la tête CTC finale (partagée) produit une prédiction intermédiaire. Pendant l'entraînement, ces prédictions reçoivent une perte CTC auxiliaire (poids 0,3). Leur distribution softmax est aussi projetée par une couche linéaire et ajoutée à la représentation cachée, ce qui permet aux couches suivantes de corriger les erreurs des précédentes. La configuration (`sc_taps`, `sc_cond`) est enregistrée dans `config.json` ; `scctc.from_config(model)` installe le mécanisme.

**Alphabet.** 36 symboles : le blanc CTC (`<blank>`, indice 0), l'espace, les lettres latines, `ɔ ɖ ɛ` et cinq diacritiques combinants (`̀ ́ ̂ ̄ ̌`). Le texte est donc produit en forme décomposée (NFD) ; recomposez-le en NFC.

## Utilisation (décodage glouton)

```python
import json, sys, unicodedata
import torch, soundfile as sf
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import Wav2Vec2BertConfig, Wav2Vec2BertForCTC, SeamlessM4TFeatureExtractor

d = snapshot_download("VynoDePal/fongbe-w2v-bert-2.0-sc-ctc")
sys.path.insert(0, d + "/src")
import scctc

cfg = Wav2Vec2BertConfig.from_pretrained(d)
model = Wav2Vec2BertForCTC(cfg)
scctc.from_config(model)                       # InterCTC + Self-Conditioned CTC
model.load_state_dict(load_file(d + "/model.safetensors"))
model.eval()
fe = SeamlessM4TFeatureExtractor.from_pretrained(d)
vocab = json.load(open(d + "/vocab.json", encoding="utf-8"))

wav, sr = sf.read("audio.wav", dtype="float32")   # mono, 16 kHz
x = fe(wav, sampling_rate=16000, return_tensors="pt")["input_features"]
with torch.inference_mode():
    ids = model(input_features=x).logits[0].argmax(-1).tolist()

chars, prev = [], -1
for i in ids:
    if i != prev and i != 0:
        chars.append(vocab[i])
    prev = i
print(unicodedata.normalize("NFC", " ".join("".join(chars).split())))
```

Pour un audio long, découpez-le en tranches d'environ 20 s. Le décodage glouton est moins précis que le décodage en faisceau avec KenLM du système complet.

## Entraînement

1. Affinage CTC de `facebook/w2v-bert-2.0` avec InterCTC + Self-Conditioned CTC sur environ 359 h (154 224 énoncés), puis plusieurs prolongations.
2. Moyenne de poids 50/50 de deux de ces modèles (« a3h »).
3. Finition de 4 000 pas à taux faible (encodeur 5e-6, tête 1,5e-5), avec arrêt anticipé, sur les données vérifiées seulement : `Train_reliable` (sans les voix de validation) et `Train_religious` (sans le livre des Juges).

Les hyperparamètres exacts de cette dernière étape sont dans `training_meta.json`.

**Données** : compétition Zindi (`Train_reliable`, `Train_religious`, `Train_uncertain` réétiqueté automatiquement) et corpus [J'aime Ma Langue](https://huggingface.co/datasets/JaimeMaLangue/JML-fon-speech-v1) (transcriptions et pseudo-étiquettes filtrées).

## Résultats

Sur nos 2 590 clips de validation (voix jamais entendues + livre des Juges), métrique officielle de la compétition (taux d'erreur syllabique pondéré, lettres et ton, composite « général + 0,5 × religieux », plus bas = meilleur) :

| Décodage | Score |
|---|---|
| Faisceau + KenLM + vérification XLS-R | 0,1203 |
| Dans le système union avec FonW2V | 0,1187 |

En INT8 avec KenLM et vérification XLS-R, ce modèle a obtenu 0,069236 au classement public Zindi ; dans le système union, 0,068408.

## Limites

- Évalué seulement sur les données de la compétition (parole lue, lectures bibliques).
- Les erreurs restantes portent surtout sur les tons.
- Pas de ponctuation, de majuscules ni de chiffres.

## Licence et conditions

La base `facebook/w2v-bert-2.0` est sous licence MIT. Les poids affinés dérivent des données de la compétition Zindi et du corpus J'aime Ma Langue, dont les conditions s'appliquent. La licence de ces poids reste à préciser par l'auteur.

Auteur : [VynoDePal](https://huggingface.co/VynoDePal).

