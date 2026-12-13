# Smoke test Joint CTC/Attention sur W2V-BERT (500 pas)

29/11/2026. Départ de runs/w2v/best.pt, 4 dernières couches dégelées (20 à 23, 96,7 M paramètres), Mini-AED B 4 × 256
repris (runs/aed_B/ckpt_1500.pt). Aucun checkpoint existant ni aucune soumission modifiés. Ensemble de confirmation
(714 + 351 clips) jamais chargé. Critère : score Zindi général + 0,5 × religieux.

## Conclusion

L'entraînement est stable, mais aucun groupe ne bat la production. Le joint (B) dégrade même légèrement le top 1
CTC + KenLM, de façon significative face à la production et face à la poursuite CTC seule (A). Le décodeur AED
progresse nettement mais n'apporte rien au reclassement, ni sur ses propres candidats ni à candidats identiques.
Verdict non définitif (500 pas, taux constant sans décroissance), mais tous les signaux vont dans le même sens.

## Configuration

- Groupes : A = CTC seul ; B = 0,8 CTC + 0,2 attention ; C = Mini-AED seul sur encodeur entièrement gelé.
- Taux : encodeur 5e-6, tête CTC 1e-5, décodeur 3e-4 ; warmup 50 pas ; AdamW ; lots de 90 s ; masquage temporel 5 %
  identique pour les trois groupes ; mêmes lots dans le même ordre (même graine).
- Couches gelées en mode évaluation ; contrôle au pas 0 : aucun gradient sur les couches gelées (et aucun sur
  l'encodeur en C). Pas de tête tonale auxiliaire.
- Réglages (poids de fusion) sur l'ensemble de réglage (1 254 clips), mesures sur le test (1 249 clips).
- N-best : faisceau 32 + KenLM A_5 (α 0,5, β 0,5), 16 hypothèses distinctes, pour la production, A et B.
- Essai de bout en bout de 20 pas réussi avant le smoke test ; logits recalculés identiques aux dumps (argmax 100 %).

## Stabilité et gradients

- Aucun pas ignoré ; norme du gradient encodeur 0,19 à 0,36 ; mémoire 7 Go (A), 9 Go (B).
- B : cosinus entre gradients CTC et attention sur les couches dégelées moyen 0,054 (min −0,18, négatif 18 % des
  mesures) ; ratio des normes attention / CTC ≈ 0,99. Objectifs compatibles, presque orthogonaux.
- Décodeur (NLL par caractère, réglage) : B 1,09 → 0,87 ; C (encodeur gelé) 1,09 → 0,96. L'adaptation de l'encodeur
  aide le décodeur à apprendre.
- CTC glouton sur le réglage : 0,1687 → A 0,1670, B 0,1674.

## Résultats sur le test (1 249 clips)

| Système | Critère | Δ vs production [IC 95 %] | Δ vs référence [IC 95 %] | Oracle@16 | TER conditionnel | Tons minoritaires corrects |
|---|---|---|---|---|---|---|
| Production top 1 | 0,1232 | — | — | 0,0815 | 0,0327 | 61,7 % |
| A top 1 (CTC poursuivi) | 0,1293 | +0,0062 [−0,0006 ; +0,0135] | — | 0,0873 | 0,0326 | 61,4 % |
| B top 1 (joint) | 0,1312 | +0,0081 [+0,0016 ; +0,0155] | vs A +0,0019 [+0,0001 ; +0,0035] | 0,0876 | 0,0331 | 61,3 % |
| B re-réglé (CTC+KenLM) | 0,1306 | +0,0074 | vs B top 1 −0,0006 [−0,0016 ; +0,0003] | 0,0876 | 0,0330 | 61,6 % |
| B + AED joint | 0,1308 | +0,0076 | vs B re-réglé +0,0002 [−0,0008 ; +0,0012] | 0,0876 | 0,0330 | 61,4 % |
| Glouton production / A / B | 0,1445 / 0,1455 / 0,1463 | — | A vs P +0,0009 ; B vs A +0,0008 (n.s.) | — | 0,0367 / 0,0372 / 0,0373 | 64,3 / 63,9 / 63,9 % |

## À candidats identiques (N-best de production)

| Score utilisé | Critère | Δ vs référence [IC 95 %] |
|---|---|---|
| CTC production + KenLM re-réglé (référence) | 0,1235 | — |
| CTC de A + KenLM | 0,1241 | +0,0007 [−0,0004 ; +0,0017] |
| CTC de B + KenLM | 0,1239 | vs A −0,0003 [−0,0014 ; +0,0009] |
| CTC de B + KenLM + AED joint | 0,1240 | vs CTC B +0,0002 [−0,0009 ; +0,0013] |
| CTC production + KenLM + AED C (gelé, 500 pas de plus) | 0,1233 | −0,0002 [−0,0007 ; +0,0003] |
| CTC production + KenLM + AED B1500 (smoke précédent) | 0,1228 | −0,0007 [−0,0019 ; +0,0002] |

Choix correct entre top 1 et alternative (8 437 paires, test) : AED joint seul 67,9 % (C 66,4 %, B1500 64,2 %),
avec mémoire permutée 49,7 % ; CTC 76,1 % ; fusion de production 79,8 % ; fusion + AED joint 79,4 %.
Paires à un ton minoritaire : fusion de production 54,5 %, fusion + AED joint 53,5 %.

## Lecture

- Le dégel à taux constant depuis un checkpoint déjà en fin de décroissance perturbe légèrement l'encodeur ; c'est vrai
  pour A comme pour B, et cohérent avec nos reprises précédentes (w2vu, w2v_ctcc2k) qui n'ont jamais battu best.pt.
- La dégradation n'est pas seulement un effet de calibration avec KenLM : à candidats identiques, le CTC de A et de B
  classe aussi un peu moins bien que celui de la production, et l'oracle@16 des N-best de A et B se dégrade.
- Le décodeur joint lit mieux l'audio, mais son information reste redondante avec le CTC (aucun gain en fusion),
  comme pour le Mini-AED gelé et les sondes.
- Aucun gain sur les tons minoritaires ni sur le TER conditionnel.

## Recommandation

1. Ne pas prolonger cette configuration. Seule variante qui resterait défendable : un run plus long avec
   décroissance du taux jusqu'à zéro, pour vérifier si la dégradation vient du taux constant ; probabilité de gain
   faible au vu de nos reprises passées.
2. Neural Oracle Search : à réserver à des variables issues d'une source acoustique indépendante.
3. Encodeur tonal indépendant : d'abord un diagnostic peu coûteux (voir ci-dessous) avant tout entraînement.

## Faisabilité d'un encodeur acoustique tonal indépendant (étude, rien n'est lancé)

- Entrée : audio brut par syllabe, segments donnés par l'alignement forcé déjà validé (aucun échec, 78 % des débuts
  à ±40 ms). Variables : contour F0 normalisé par locuteur/clip (semitons, interpolé, pente, niveau relatif aux
  syllabes voisines), énergie, durée, 40 bandes mel, contexte d'une syllabe de part et d'autre.
- Modèle : petit CNN/BiGRU syllabique de 0,5 à 3 M paramètres (2 à 12 Mo en INT8), sortie = probabilité du ton.
  Usage : ne noter que les syllabes où les hypothèses du N-best diffèrent par le ton.
- Coût CPU : F0 par autocorrélation (torchaudio detect_pitch_frequency) et réseau syllabique : RTF ajouté estimé
  < 0,02, compatible avec la marge de 0,287 ; pyin serait trop lent sur un seul thread.
- Données : 138 h d'entraînement + Train_uncertain filtré, avec segments par alignement forcé (~1 h de GPU).
- Risques : bruit d'annotation tonale ; le signal de Whisper venait de l'interaction acoustique + contexte, pas de
  l'acoustique seule (terme acoustique seul ≈ un tiers du gain) ; plafond réaliste ≈ −0,001 à −0,002.
- Diagnostic préalable proposé (~1 à 2 h) : classifieur simple sur F0 + mel par syllabe, évalué exactement comme les
  sondes (bon choix quand CTC + KenLM se trompe, apport dans la régression logistique, reclassement). Ne poursuivre
  que s'il dépasse nettement 50 % sur les paires où le contrôle se trompe.

## Fichiers

- joint_s500.json / joint_s500.csv.
- Scripts : code/train_joint.py, analyze_joint.py, nb_subset.py, score_aed.py (option --lpref), run_joint.sh.
- Sur l'instance : runs/joint_A, runs/joint_B (ckpt_500.pt, val_lp.pkl), runs/joint_C (dec_500.pt), diag_joint/.
