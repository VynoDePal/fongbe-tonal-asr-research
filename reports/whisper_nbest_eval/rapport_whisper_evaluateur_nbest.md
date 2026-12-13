# Whisper Medium comme évaluateur des N-best de W2V-BERT

29/11/2026. Aucun entraînement, aucun checkpoint modifié, aucune soumission modifiée, aucune donnée externe.
Critère : score Zindi général + 0,5 × religieux (plus bas = meilleur).

## Conclusion

Whisper apporte une information que les scores CTC et KenLM ne contiennent pas, mais en petite quantité.
Ajouté au score CTC + KenLM, il améliore la sélection dans le N-best de W2V-BERT de 0,004 à 0,006 sur
2 590 clips indépendants, avec un intervalle de confiance qui exclut zéro. Un simple re-réglage de
CTC + KenLM n'apporte rien sur les mêmes clips. Le gain ne récupère toutefois qu'environ 10 % de l'écart
avec l'oracle, et Whisper ne peut pas tourner en production dans les règles de frugalité.

## Protocole

- Hypothèses W2V-BERT : `runs/w2v/best.pt` (log-probabilités BF16 de `lm/val_logprobs_w2v.pkl`), KenLM A_5, α 0,5, β 0,5.
  Faisceau de production 32 (16 hypothèses distinctes max.) et faisceau élargi 64 (32 max.).
- Hypothèses Whisper : 8 faisceaux et glouton déjà décodés avec `runs/whisper/best.pt` (pas 23 000).
- Score Whisper : teacher forcing, préfixe `<|startoftranscript|><|yo|><|transcribe|><|notimestamps|>` vérifié
  identique à l'entraînement, même tokenizer, mêmes mel, même encodeur à longueur variable, une passe
  d'encodeur par audio réutilisée pour toutes ses hypothèses. Aucune génération.
- Variantes : somme, normalisation par jeton, caractère, syllabe, différence locale (jetons qui diffèrent du top 1).
- Réglage : coefficients choisis sur l'échantillon des 1 000 clips (700 généraux + 300 religieux, graine 0,
  le même que les diagnostics précédents), puis évalués sur les 2 590 autres clips de validation.
  Une validation croisée à 5 plis sur les 1 000 clips est aussi fournie (`wnb_1000.json`).
- Significativité : bootstrap apparié par clip, 1 000 tirages, stratifié général / religieux.
- Incertitude sans référence (reclassement sélectif) : marge entre les deux meilleurs scores du faisceau de production.
- Coût mesuré : 0,12 s de GPU par clip pour ~25 hypothèses ; 7 min 17 s pour toute la validation (8 h d'audio).
- Contrôles : top 1 de production reproduit sur 3 590/3 590 clips ; empreinte de `runs/whisper/best.pt` et des
  14 fichiers protégés inchangée ; 12 hypothèses Whisper sur 90 413 contiennent un caractère hors vocabulaire W2V.

## Étape 1 — Complémentarité (validation complète, 3 590 clips)

| Système | Général | Religieux | Critère |
|---|---|---|---|
| W2V-BERT + KenLM, top 1 (production) | 0,1124 | 0,0386 | 0,1318 |
| Whisper, top 1 faisceau 8 | 0,1307 | 0,0493 | 0,1553 |
| Whisper, glouton | 0,1328 | 0,0518 | 0,1587 |
| Oracle W2V@8 | 0,0844 | 0,0237 | 0,0962 |
| Oracle W2V@16 | 0,0806 | 0,0226 | 0,0919 |
| Oracle W2V@32 (faisceau 64) | 0,0736 | 0,0210 | 0,0841 |
| Oracle Whisper@8 | 0,0917 | 0,0277 | 0,1055 |
| Oracle des deux top 1 | 0,0954 | 0,0301 | 0,1104 |
| Oracle N-best combinés (W2V 16 + Whisper 8) | 0,0657 | 0,0160 | 0,0737 |
| Oracle N-best combinés (W2V 32 + Whisper 8) | 0,0614 | 0,0151 | 0,0690 |

Par clip : Whisper fait mieux dans 19,4 % des cas, W2V-BERT dans 35,4 %, égalité 45,2 %
(général 23,2 / 39,7 ; religieux 11,6 / 26,7). Les deux top 1 sont identiques sur 32,7 % des clips ;
leur erreur moyenne est alors de 0,026, contre 0,117 (W2V) et 0,141 (Whisper) quand ils divergent.

| Erreurs du top 1 | W2V-BERT | Whisper | Communes | Part commune |
|---|---|---|---|---|
| Ton | 2 788 | 3 120 | 1 838 | 45 % |
| Lettres | 2 576 | 3 348 | 1 631 | 38 % |
| Insertions | 716 | 995 | 490 | 40 % |
| Suppressions | 1 996 | 1 625 | 880 | 32 % |

Tons minoritaires dans leur contexte (4 263 syllabes de référence) : W2V-BERT correct à 60,8 %, Whisper à 61,4 %.
Sur les 1 346 erreurs de ton de W2V-BERT à ces positions, Whisper a la bonne syllabe dans 18,4 % des cas.
Tons majoritaires : 95,6 % contre 95,2 % ; Whisper corrige 49,1 % des 529 erreurs de ton de W2V-BERT.
Whisper ne règle donc pas le problème des tons minoritaires : il le partage.

## Étape 3 — Pouvoir discriminant (N-best de production, 2 590 clips indépendants)

| Score | AUC paires intra-clip | ROC-AUC meilleure hyp. | PR-AUC | Spearman score / −erreur |
|---|---|---|---|---|
| CTC exact | 0,632 | 0,657 | 0,283 | 0,327 |
| Fusion CTC + KenLM (0,5 / 0,5) | 0,655 | 0,692 | 0,310 | 0,367 |
| Fusion du faisceau de production | 0,650 | 0,688 | 0,307 | 0,360 |
| Whisper seul (somme) | 0,657 | 0,676 | 0,326 | 0,367 |
| Fusion CTC + KenLM + Whisper | **0,676** | **0,699** | **0,337** | **0,404** |

Choix correct entre le top 1 et une alternative d'erreur différente (%) :

| Paires | n | CTC | KenLM | CTC+KenLM | Whisper | CTC+KenLM+Whisper |
|---|---|---|---|---|---|---|
| Toutes | 18 820 | 74,7 | 69,2 | 78,6 | 77,5 | **79,5** |
| 1 syllabe, ton seul | 7 207 | 79,7 | 74,3 | 81,0 | 80,7 | **82,4** |
| — bonne réponse au ton minoritaire | 1 334 | 55,8 | 42,5 | 51,2 | **56,6** | 54,0 |
| — bonne réponse au ton majoritaire | 3 654 | 88,5 | 87,0 | 91,7 | 89,7 | **92,5** |
| 1 syllabe, autre | 3 595 | 74,5 | 66,4 | 80,0 | 78,6 | **80,3** |
| 2 syllabes | 5 739 | 73,8 | 68,1 | 78,8 | 76,9 | **79,6** |
| 3 syllabes et plus | 2 279 | 61,7 | 60,0 | 68,5 | 67,4 | **68,9** |

- Les normalisations (jeton, caractère, syllabe) donnent les mêmes résultats que la somme à ±0,3 point.
- La différence locale est au niveau du hasard sur les paires tonales (53 %) : la probabilité du jeton modifié
  ne discrimine pas. Le signal de Whisper vient de l'effet de la modification sur les jetons suivants, donc
  surtout de son décodeur autorégressif plutôt que d'une meilleure perception acoustique du ton.
- Sur les tons minoritaires, KenLM se trompe davantage que le hasard (42,5 %) et Whisper est le meilleur score
  (56,6 %), mais tous restent proches de 50 %.

## Étape 4 — Reclassement (réglage sur 1 000 clips, test sur 2 590 clips indépendants)

Production sur ces clips : 0,1335. Δ < 0 = amélioration.

| Ensemble d'hypothèses | Méthode | Critère | Δ vs production [IC 95 %] | Δ vs contrôle [IC 95 %] | Écart oracle récupéré |
|---|---|---|---|---|---|
| Production (16 hyp.) | Contrôle CTC+KenLM re-réglé | 0,1333 | −0,0003 [−0,0009 ; +0,0003] | — | 0,7 % |
| Production (16 hyp.) | Fusion + Whisper | 0,1298 | −0,0038 [−0,0053 ; −0,0023] | −0,0035 [−0,0050 ; −0,0020] | 9,3 % |
| Production (16 hyp.) | Sélectif | 0,1293 | −0,0042 [−0,0055 ; −0,0031] | −0,0039 [−0,0053 ; −0,0028] | 10,4 % |
| Production (16 hyp.) | Whisper seul | 0,1318 | −0,0018 [−0,0038 ; +0,0001] | −0,0015 [−0,0034 ; +0,0003] | 4,3 % |
| Faisceau 64 (32 hyp.) | Contrôle re-réglé | 0,1336 | +0,0000 [−0,0013 ; +0,0015] | — | −0,1 % |
| Faisceau 64 (32 hyp.) | Fusion + Whisper | 0,1294 | −0,0041 [−0,0058 ; −0,0025] | −0,0041 [−0,0055 ; −0,0029] | 8,5 % |
| Faisceau 64 (32 hyp.) | Sélectif | 0,1282 | −0,0053 [−0,0070 ; −0,0036] | −0,0054 [−0,0071 ; −0,0038] | 11,0 % |
| W2V 16 + Whisper 8 | Contrôle re-réglé | 0,1324 | −0,0011 [−0,0027 ; +0,0008] | — | 1,9 % |
| W2V 16 + Whisper 8 | **Fusion + Whisper** | **0,1276** | **−0,0059 [−0,0086 ; −0,0029]** | −0,0049 [−0,0069 ; −0,0026] | 9,9 % |
| W2V 16 + Whisper 8 | Sélectif | 0,1304 | −0,0032 [−0,0053 ; −0,0007] | −0,0021 [−0,0048 ; +0,0009] | 5,3 % |

Coefficients choisis sur les 1 000 clips :
- production, fusion : CTC + 0,25 KenLM + 1,0 × mots + 0,5 × Whisper (somme) ;
- faisceau 64, sélectif : Whisper n'intervient que si la marge du faisceau est < 2 ; score du faisceau + 0,5 × Whisper/syllabe ;
- union, fusion : CTC + 0,75 KenLM + 0,5 × Whisper/syllabe.

Bilan des erreurs (corrigées → créées) :
- faisceau 64 sélectif : 845 clips modifiés, 866 → 621 (ton 299 → 192) ;
- union fusion : 909 clips modifiés, 1 053 → 773 (ton 310 → 242), dont 10,4 % de choix d'une hypothèse propre à Whisper.

En validation croisée sur les 1 000 clips seuls, les gains sont plus faibles : production fusion −0,0014
(non significatif), sélectif −0,0022 (significatif), faisceau 64 fusion −0,0035 (significatif).
Le gain réel se situe donc probablement entre 0,002 et 0,006.

## Étape 5 — Ce que cela implique

**Whisper apporte-t-il une information nouvelle ?** Oui, modestement. Le contrôle re-réglé ne gagne rien,
alors que l'ajout du score Whisper gagne 0,004 à 0,006 sur des clips indépendants. Seules 32 à 45 % des
erreurs sont communes aux deux modèles. Mais l'information utile vient surtout du décodeur autorégressif
(effet sur les jetons suivants), pas d'une meilleure écoute des tons minoritaires, que Whisper rate autant
que W2V-BERT. Le reclassement récupère environ 10 % de l'écart oracle de 0,041 à 0,060.

**Production.** Impossible telle quelle : Whisper Medium pèse ~770 Mo en INT8 en plus de W2V-BERT (605 Mo
avec KenLM), et le scoring de ~25 hypothèses sur un seul thread CPU dépasserait largement la marge de RTF
(0,713 utilisés sur 1).

**Stratégies de transfert possibles** (non lancées, à valider) :
1. Tête de rescoring autorégressive légère sur l'encodeur W2V-BERT (2 à 4 couches, ~20–40 M paramètres),
   entraînée sur les transcriptions d'entraînement, utilisée seulement pour re-scorer le N-best. C'est la
   piste la plus directe, puisque le gain semble venir du caractère autorégressif. Gain plafond attendu : ~0,005.
2. Distillation des préférences de Whisper sur le N-best vers un petit reclasseur. Risque élevé : les
   variables disponibles en production (CTC, KenLM, longueurs) ne contiennent justement pas cette information.
3. Distillation au niveau séquence vers W2V-BERT (cibles douces sur le N-best). Proche du MWER, qui n'a rien
   donné ; à éviter.

## Fichiers

- `wnb_holdout.json` / `wnb_holdout.csv` : réglage sur 1 000 clips, test sur 2 590 clips indépendants.
- `wnb_1000.json` / `wnb_1000.csv` : validation croisée sur les 1 000 clips.
- Scripts : `code/wnb_prepare.py`, `code/wnb_whisper_score.py`, `code/wnb_analyze.py`, `code/run_wnb.sh`.
- Sur l'instance : `/workspace/zindi/diag_wnb/` (N-best et scores Whisper de toute la validation).
