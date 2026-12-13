# FonW2V-300M (interne)

Poursuite du préentraînement autosupervisé wav2vec 2.0 de omniASR_W2V_300M sur l'audio fongbe.
Audit : ../docs/fonw2v/AUDIT-2026-12-08.md.

## Phase 2 : corpus SSL

    python -I scripts/prepare_dataset.py --config configs/data/corpus_v1.yaml --sample 300   # essai
    python -I scripts/prepare_dataset.py --config configs/data/corpus_v1.yaml                # complet
    python -I scripts/validate_dataset.py --corpus /workspace/fonw2v/corpus_v1
    python -I -m unittest discover -s tests -t .

Les sources ne sont jamais modifiées ; les manifests pointent vers les fichiers d'origine avec un début et une longueur en échantillons.
Les colonnes de transcription sont retirées dès la lecture des CSV.
