# Sondes linéaires sur les couches de W2V-BERT — étape 0

29/11/2026. Encodeur `runs/w2v/best.pt` entièrement gelé. Aucun entraînement du Mini-AED ni de l'encodeur,
aucun checkpoint ni aucune soumission modifiés. Critère : score Zindi général + 0,5 × religieux.

## Conclusion

Les couches profondes encodent très bien les tons (95 % de précision), mais elles répètent les erreurs du CTC.
Les couches basses s'en écartent davantage, mais se trompent trop souvent. Aucune couche ne corrige mieux que le
hasard les paires où CTC + KenLM se trompe (au mieux 49 %), et aucune n'améliore significativement le reclassement
face à la production. L'encodeur gelé ne contient donc pas d'information tonale exploitable au-delà de celle
qu'utilise déjà le CTC : brancher le Mini-AED sur une couche intermédiaire a peu de chances d'aider.

## Protocole et prévention des fuites

- Validation répartie en réglage / test / confirmation, par locuteur (général) et par chapitre des Juges (religieux) :
  réglage 833 + 421 clips, test 829 + 420, confirmation 714 + 351 (jamais extraite ni utilisée).
- 22 clips exclus : 5 transcriptions présentes dans l'entraînement CTC, 17 doublons.
- Limite : la validation religieuse a un seul locuteur (BIBLE_L01), aussi présent à l'entraînement du CTC.
- Deux sources d'entraînement des sondes, testées séparément : A = 8 000 clips de Train_reliable (16,8 h, 363 locuteurs,
  vus par l'encodeur) ; B = 8 000 clips de Train_uncertain filtré (23 h, 66 locuteurs, jamais vus). Aucun locuteur de
  validation, aucune transcription de validation.
- Sondes : régression logistique multinomiale indépendante par couche (4, 8, 12, 16, 20, 22, 23, 24), 5 classes
  (sans ton, haut, bas, montant, autre), régularisation choisie sur le réglage.
- Syllabes : découpage officiel (identique à `syllabify` sur 100 % des clips), segments par alignement forcé CTC sur
  le texte sans tons, moyenne des états cachés sur chaque segment. Top 1 aligné sans référence.
- Choix de la couche : validation croisée par locuteur / chapitre sur le réglage, selon le reclassement du N-best.
- IC 95 % : bootstrap apparié par clip, 1 000 tirages.

## Fiabilité des alignements (W2V-BERT contre CTC 1B, 61 955 syllabes)

- Aucun échec d'alignement (référence et top 1), logits CTC recalculés identiques à ceux de référence.
- Les pics CTC des deux modèles sont décalés d'environ 5 trames (100 ms, p10–p90 : 3 à 8).
- Après retrait du décalage médian par clip : début à ±1 trame 57,8 %, à ±2 trames 77,7 % ; IoU moyen 0,58 ; IoU ≥ 0,5 : 70 %.
- La précision des sondes dépend peu de la fiabilité : couche 24 (A) 95,6 % si IoU ≥ 0,5, 92,8 % sinon.

## Résultats par couche (ensemble de test, 1 249 clips)

Repères : a priori du ton par syllabe 78,5 % (macro-F1 53,3 ; tons minoritaires 33,0 %) ; ton le plus fréquent 55,6 %.

| Couche | Précision A / B | Macro-F1 A | Tons minoritaires A | Erreurs de ton du top 1 : sonde préfère la référence (A) | Fausses alertes si top 1 correct (A) | Paires où le contrôle se trompe : bon choix A / B |
|---|---|---|---|---|---|---|
| 4 | 77,2 / 75,8 | 64,7 | 56,7 | 42,2 % | 20,7 % | 47,7 / 49,4 |
| 8 | 84,2 / 82,6 | 75,1 | 62,7 | 38,7 % | 13,3 % | 43,9 / 47,7 |
| 12 | 89,8 / 87,3 | 84,6 | 64,2 | 31,5 % | 7,1 % | 40,6 / 49,1 |
| 16 | 94,3 / 92,3 | 88,0 | 65,8 | 25,2 % | 2,2 % | 35,8 / 45,4 |
| 20 | 94,6 / 93,0 | 90,4 | 66,7 | 24,1 % | 1,8 % | 35,2 / 43,7 |
| 22 | 95,1 / 93,1 | 91,7 | 66,9 | 20,7 % | 1,4 % | 31,3 / 41,9 |
| 23 | 95,1 / 92,9 | 91,5 | 66,3 | 20,8 % | 1,4 % | 31,2 / 39,6 |
| 24 | 94,8 / 92,6 | 91,7 | 66,7 | 19,9 % | 1,6 % | 29,4 / 38,5 |

914 erreurs de ton du top 1 sur 27 969 syllabes appariées (434 sur un ton de référence minoritaire). Sur ces 434,
la sonde préfère le ton de référence : couche 4 41,2 %, couche 24 16,1 %.
Classes (couche 24, A) : sans ton 95,9 %, haut 94,1 %, bas 86,6 %, montant 91,8 % de rappel.

## Complémentarité et reclassement (N-best de production, test)

Production 0,1232 ; contrôle CTC+KenLM re-réglé 0,1235 ; oracle@16 0,0815 (écart 0,042).

| Score ajouté à CTC+KenLM | Critère | Δ vs production [IC 95 %] | Δ vs contrôle [IC 95 %] | Écart oracle récupéré |
|---|---|---|---|---|
| A priori du ton par syllabe | 0,1234 | +0,0002 [−0,0010 ; +0,0015] | −0,0001 [−0,0011 ; +0,0009] | −0,6 % |
| Sonde A couche 4 (retenue sur le réglage) | 0,1226 | −0,0006 [−0,0018 ; +0,0005] | −0,0009 [−0,0018 ; −0,0001] | 1,4 % |
| Sonde B couche 12 (meilleure source B) | 0,1226 | −0,0006 [−0,0020 ; +0,0008] | −0,0009 [−0,0018 ; +0,0001] | 1,4 % |
| Sonde A couche 16 | 0,1231 | −0,0001 [−0,0012 ; +0,0010] | −0,0004 [−0,0008 ; −0,0001] | 0,2 % |
| Sonde A couche 24 | 0,1231 | −0,0001 [−0,0011 ; +0,0010] | −0,0004 [−0,0009 ; +0,0002] | 0,0 % |
| Repère : Whisper Medium (étude précédente) | — | −0,0047 [−0,0060 ; −0,0033] | — | 11,4 % |

Les écarts significatifs face au contrôle viennent surtout d'un contrôle légèrement moins bon que la production sur
ce test. Aucune couche n'est significative face à la production.

Régression logistique sur 8 437 paires top 1 / variante (test) : CTC+KenLM seul AUC 0,711 ; ajouter une sonde baisse
significativement la perte logistique pour toutes les couches, au mieux couche 16 (−0,0097 [−0,0138 ; −0,0052],
AUC 0,724). Il existe donc une petite information statistique, trop faible pour changer les choix.

Paires à un ton dont la bonne réponse est minoritaire (637) : CTC exact 59,5 % ; fusion de production 54,5 % ;
fusion + couche 4 55,7 % ; fusion + couche 23 56,0 %.

## Lecture

- Plus la couche est profonde, plus la sonde est précise et plus elle partage les erreurs du CTC (fausses alertes
  de 20,7 % à 1,6 %, accord avec le top 1 erroné croissant).
- Les couches basses divergent davantage du CTC, mais leur avis contraire n'a raison que dans 48 à 49 % des cas.
- L'information tonale manquante n'est pas dans l'encodeur gelé : le gain de Whisper vient d'un encodeur indépendant.

## Conséquences pour la suite

1. Mini-AED sur couche intermédiaire gelée : déconseillé (plafond probable ≈ −0,001, non significatif).
2. Neural Oracle Search sur les représentations gelées de W2V-BERT : même limite ; à réserver à des variables issues
   d'un modèle indépendant ou d'un encodeur réentraîné.
3. Joint CTC/attention avec dégel progressif : seule piste qui change les représentations, donc la seule que ce
   résultat n'invalide pas. Risque : nos reprises précédentes de W2V-BERT n'ont rien donné.
4. Ensemble de confirmation (714 + 351 clips) intact pour valider tout gain futur.

## Fichiers

- `analyse.json`, `analyse.csv`, `split.json` (découpage et identifiants des sondes).
- Scripts : `code/probe_lib.py`, `probe_split.py`, `probe_extract.py`, `probe_train.py`, `probe_analyze.py`, `run_probe.sh`.
- Sur l'instance : `/workspace/zindi/diag_probe/` (représentations par syllabe, sondes).
