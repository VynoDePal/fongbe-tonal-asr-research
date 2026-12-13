# Smoke test Mini-AED 4 × 256 sur l'encodeur W2V-BERT gelé

29/11/2026. Expérience exploratoire de 1 500 pas. Aucun checkpoint existant ni aucune soumission modifiés,
aucune distillation Whisper, aucun MWER. Critère : score Zindi général + 0,5 × religieux (plus bas = meilleur).

## Conclusion

- B utilise réellement l'audio : perte de 1,07 nat par caractère contre 2,60 avec la mémoire d'un autre clip,
  et 1,73 pour le contrôle textuel A.
- Mais cette information est redondante avec le CTC : ajouté à CTC + KenLM, B ne fait gagner que −0,0005
  [−0,0013 ; +0,0003] sur les 2 590 clips indépendants, et ne fait pas mieux que A (+0,0001 [−0,0005 ; +0,0007]).
- Les deux décodeurs apprennent encore (−16 % de perte sur les 500 derniers pas pour B) : pas de verdict définitif.
- L'INT8 préserve le classement (98 % des paires dans le même ordre, 99,7 % de choix identiques).

## Protocole

- Données : les 138 h de W2V-BERT (63 007 clips). A et B voient les mêmes lots dans le même ordre (même graine).
- B : encodeur `runs/w2v/best.pt` gelé (aucun gradient vérifié au pas 0), BF16, masquage temporel 5 %.
- AdamW lr 1e-3, warmup 200 pas, lots de 180 s d'audio, lissage 0,1, dropout 0,1, 1 500 pas, sans décroissance.
- Warmup : 200 au lieu de 500. Sur 1 500 pas, 500 pas de warmup auraient laissé un tiers de l'essai sous le taux
  nominal. Pour un décodeur de 4,5 M paramètres, 200 pas suffisent : aucune instabilité, aucun pas ignoré,
  norme du gradient entre 0,4 et 0,55.
- Décisions (checkpoint, coefficients) prises uniquement sur les 1 000 clips de réglage (validation croisée 5 plis
  pour le checkpoint). Évaluation finale unique sur les 2 590 autres clips.
- Biais historique : `runs/w2v/best.pt`, KenLM et α/β ont déjà été choisis sur toute la validation, ces 2 590
  clips compris. Ce biais avantage la production, pas le Mini-AED.
- IC 95 % : bootstrap apparié par clip, 1 000 tirages, stratifié général / religieux.

## Tests unitaires (tous réussis avant l'entraînement)

| Test | Résultat |
|---|---|
| A sans aucun paramètre acoustique | B 4 496 165 param., A 3 178 533 |
| Absence de fuite causale (A, B) | écart avant la position modifiée 0, après 1,8 à 2,6 |
| Masques de padding : lot = calcul unitaire (A, B) | écart max 4,8e-7 ; sans masque mémoire 5e-3 (le masque agit) |
| Positions remplies ignorées dans la perte | OK |
| Partage des clés/valeurs de cross-attention | écart 0 |
| Teacher forcing = calcul pas à pas | écart ≤ 2,4e-6 |
| Perte d'entraînement = score de séquence | OK |
| Dropout inactif en évaluation, hypothèse vide scorée | OK |
| Export INT8 (25 et 42 couches Linear) | OK |
| Vocabulaire 36 + `<sos/eos>` ; caractères perdus | 0 sur 5 295 462 |

Contrôles du pipeline : logits CTC recalculés identiques à ceux de référence (argmax 100 %), scores GPU et CPU FP32
identiques à 1e-4 nat près.

## Courbes (1 000 clips de réglage, NLL par caractère)

| Pas | A : NLL / précision / précision tons | B : NLL / précision / précision tons | B mémoire permutée : NLL / précision tons |
|---|---|---|---|
| 250 | 2,02 / 37,5 % / 53,8 % | 1,96 / 40,6 % / 69,7 % | 2,07 / 62,7 % |
| 500 | 1,97 / 40,0 % / 68,9 % | 1,63 / 50,6 % / 74,2 % | 2,34 / 51,5 % |
| 1 000 | 1,85 / 44,3 % / 67,8 % | 1,28 / 59,5 % / 77,8 % | 2,53 / 49,1 % |
| 1 500 | 1,73 / 47,8 % / 74,3 % | 1,07 / 66,5 % / 84,8 % | 2,60 / 49,6 % |

Baisse de la NLL sur les 500 derniers pas : A −6,4 %, B −16,2 %. Les deux apprennent encore.
Norme du gradient de la cross-attention de B : 0,03 au pas 100, 0,39 au pas 1 500.

## Choix du checkpoint (validation croisée sur les 1 000 clips de réglage)

Production 0,1274 ; contrôle re-réglé 0,1277. A : 0,1287 / 0,1283 / 0,1285 (pas 500 / 1 000 / 1 500).
B : 0,1290 / **0,1269** / 0,1283. Retenus : A1000 et B1000.

## Reclassement sur les 2 590 clips indépendants

Production : 0,1335 ; écart oracle (16 hyp.) 0,041. Δ < 0 = amélioration.

| Ensemble | Méthode | Critère | Δ vs production [IC 95 %] | Δ vs contrôle [IC 95 %] | Δ vs A [IC 95 %] | Écart oracle récupéré |
|---|---|---|---|---|---|---|
| Production 16 hyp. | Contrôle CTC+KenLM re-réglé | 0,1333 | −0,0003 [−0,0009 ; +0,0003] | — | — | 0,7 % |
| Production 16 hyp. | + A textuel | 0,1329 | −0,0006 [−0,0013 ; +0,0001] | −0,0003 [−0,0008 ; +0,0001] | — | 1,5 % |
| Production 16 hyp. | + B AED | 0,1331 | −0,0005 [−0,0013 ; +0,0003] | −0,0002 [−0,0008 ; +0,0004] | +0,0001 [−0,0005 ; +0,0007] | 1,2 % |
| Production 16 hyp. | + B mémoire permutée | 0,1333 | −0,0002 [−0,0011 ; +0,0006] | +0,0001 [−0,0007 ; +0,0008] | +0,0004 [−0,0003 ; +0,0011] | 0,5 % |
| Production 16 hyp. | + A et B | 0,1344 | +0,0009 [−0,0003 ; +0,0022] | +0,0012 [−0,0000 ; +0,0024] | — | −2,2 % |
| Production 16 hyp. | B sélectif | 0,1340 | +0,0004 [−0,0001 ; +0,0010] | +0,0007 [−0,0001 ; +0,0015] | +0,0011 [+0,0003 ; +0,0017] | −1,1 % |
| Faisceau 64 | + B AED | 0,1337 | +0,0002 [−0,0012 ; +0,0015] | +0,0001 [−0,0004 ; +0,0007] | +0,0002 [−0,0004 ; +0,0008] | −0,3 % |
| Faisceau 64 | B sélectif | 0,1333 | −0,0002 [−0,0013 ; +0,0009] | −0,0002 [−0,0013 ; +0,0009] | −0,0001 [−0,0013 ; +0,0009] | 0,4 % |

Repère : Whisper Medium sur le même N-best : −0,0047 [−0,0060 ; −0,0033].

Coefficients retenus : CTC + 0,5 KenLM + b × mots + 0,05 × décodeur. 0,05 est la plus petite valeur de la grille :
le réglage donne au décodeur le poids le plus faible possible, signe qu'il n'apporte presque rien.

Bilan des erreurs (production, 2 590 clips) : + A 230 clips modifiés, solde +24 erreurs corrigées ;
+ B 276 clips, solde +17 ; + B permutée 296 clips, solde +7.

## Pouvoir discriminant et tons (paires top 1 / alternative, 2 590 clips)

| Score seul | Toutes | 1 ton | Ton minoritaire | Ton majoritaire |
|---|---|---|---|---|
| CTC exact | 74,7 | 79,7 | 55,8 | 88,5 |
| Fusion du faisceau de production | 78,4 | 81,0 | 51,3 | 91,6 |
| A textuel | 49,9 | 54,6 | 43,0 | 59,9 |
| B AED | 58,0 | 65,5 | 50,4 | 70,5 |
| B mémoire permutée | 47,8 | 50,9 | 46,4 | 53,9 |
| Repère : Whisper (rapport précédent) | 77,5 | 80,7 | 56,6 | 89,7 |

Tons minoritaires corrects dans la transcription choisie (3 121 syllabes) : production 60,4 %, + A 60,4 %,
+ B 60,7 %, + B permutée 60,6 %.

Référence préférée au top 1 erroné : A 38,7 %, B 25,5 %, B permutée 39,4 %. Avec l'audio, B donne plus souvent
raison au top 1 du CTC qu'à la référence : il reproduit les erreurs de l'encodeur qu'il lit.

## INT8 (CPU, un thread, même mémoire encodeur)

| Décodeur | Écart moyen / max FP32–INT8 | Spearman intra-clip | Paires dans le même ordre | Même choix | Critère FP32 → INT8 |
|---|---|---|---|---|---|
| A1000 | 0,12 / 0,78 nat | 0,991 | 98,6 % | 99,9 % | 0,1329 → 0,1329 |
| B1000 | 0,42 / 2,99 nats | 0,988 | 98,0 % | 99,7 % | 0,1331 → 0,1331 |

## Lecture

B apprend à lire l'encodeur, mais l'encodeur W2V-BERT a déjà été spécialisé pour le CTC : ce que B y lit est ce que
le score CTC exact contient déjà, erreurs comprises. Le gain de Whisper venait d'un encodeur indépendant et d'un
décodeur bien plus fort. À 1 500 pas, B reste très loin seul (58 % de bons choix contre 75 % pour le CTC).

## Suites possibles (non lancées)

1. Prolonger B (et A en contrôle) jusqu'à convergence, environ 8 000 à 10 000 pas avec décroissance du taux
   (~1 h 30 à 2 h de GPU), et étendre la grille des coefficients sous 0,05.
2. Mémoire prise sur une couche intermédiaire de l'encodeur (même passe, coût nul en production), moins
   spécialisée CTC, pour tester l'hypothèse de redondance.
3. Si aucune ne dépasse −0,001 avec un IC qui exclut zéro, clôturer la piste Mini-AED sur encodeur gelé.

## Fichiers

- `aed_smoke.json` / `aed_smoke.csv` : courbes, choix du checkpoint, reclassement, paires, tons, INT8.
- Scripts : `code/aed_lib.py`, `test_aed.py`, `train_aed.py`, `score_aed.py`, `int8_aed.py`, `analyze_aed.py`, `run_aed_smoke.sh`.
- Sur l'instance : `runs/aed_A`, `runs/aed_B` (checkpoints 500 / 1 000 / 1 500), `diag_aed/mem_val.npy` (mémoire encodeur
  de la validation en float16), `diag_aed/sc_all.pkl`, `diag_aed/i8_all.pkl`.
