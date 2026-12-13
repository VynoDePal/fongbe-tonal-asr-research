# Phase 1 — Diagnostic MWER sur OmniASR-CTC-300M-v2 fongbe

Date : 28/11/2026. Aucun entraînement lancé. Les 14 fichiers protégés (8 checkpoints ou systèmes INT8, 6 soumissions) ont la même empreinte SHA-256 avant et après le diagnostic, et runs/b1u/best.pt est passé en lecture seule.

Critère composite utilisé partout : score général + 0,5 × score religieux (formule Zindi par groupe, poids racine de la longueur). Plus bas = meilleur.

## 1. Conclusion

NO-GO pour les trois variantes MWER sur OmniASR-CTC-300M-v2 en l'état.

- Le signal de risque existe (marge oracle, diversité, récompenses variées), mais il est un peu moins discriminant que celui de W2V-BERT, sur lequel MWER n'a rien apporté face au contrôle CTC une fois KenLM ajouté.
- La variante avec fusion KenLM est faussée sur les données d'entraînement : le 4-gramme A_4 a été construit sur ces mêmes transcriptions. Avec KenLM, l'erreur sur l'entraînement tombe de 0,134 (glouton) à 0,061, et la diversité s'effondre (6,1 hypothèses distinctes, 20 % de clips sans variation de récompense).
- OmniASR B1U n'est plus notre meilleur système : w2v_full fait 0,0800 en public, b1u_full 0,0931 et combo_full 0,0861. Même un gain de 0,003 sur B1U ne changerait pas la soumission principale.

## 2. Audit technique

| Point vérifié | Résultat |
|---|---|
| Meilleur checkpoint | runs/b1u/best.pt (pas 6 000, init B1, données incertaines filtrées). C'est celui de b1u_full et combo_full. Glouton validation complète 0,1710 / 0,0507. Le distillé runs/kd est meilleur en glouton (0,1621 / 0,0483) mais pas avec KenLM (0,1536 contre 0,1522 sur l'échantillon), il n'est donc pas retenu |
| Architecture | Encodeur wav2vec2 24 couches, dimension 1024, 315,5 M paramètres, tête CTC 36 × 1024, entrée = forme d'onde normalisée |
| Vocabulaire | 36 symboles caractères, identique à vocab_b1.json, au système INT8 b1u_full et à W2V-BERT. Blank = indice 0, espace = indice 1 |
| Diacritiques | 66 598 transcriptions : aucun caractère hors vocabulaire, aller-retour vocabulaire → syllabes identique à 100 %. Marques tonales présentes : aigu U+0301, caron U+030C, grave U+0300, circonflexe U+0302 (156), macron U+0304 (2) |
| KenLM optimal | A_4, α 0,8, β 1, faisceau 32 (réglage refait sur les 31 configurations : 0,1329 / 0,0386 → 0,1522). Identique aux systèmes déployés (FULL_4 pour le test) |
| Cadence des trames | 49,9 trames/s, comme W2V-BERT (49,9) |
| Lot contre clip seul | Mêmes longueurs de trames et argmax identique à 100 % sur 4 clips |
| Différentiabilité MWER | mwer_lib.py réutilisé tel quel : perte finie, gradient fini sur les logits (0,0058) et la tête (0,21), aucun gradient sur les trames de remplissage, 16 hypothèses par clip, signal sur 4/4 clips |
| Réutilisation des scripts | mwer_lib.py et compare_mwer.py directement. train_w2v_mwer2.py à adapter (chargement CTCModel, entrée forme d'onde au lieu des fbank) : environ 30 min de code |

## 3. Protocole

- Mêmes 1 000 clips de validation que pour W2V-BERT (700 général + 300 Juges, graine 0, empreinte des identifiants df5798f4165e7d31) et mêmes 1 000 clips d'entraînement (graine 0, empreinte 985bb906630c0e24).
- Probabilités : B1U en FP32 sur GPU ; W2V-BERT en BF16 autocast sur GPU (log-softmax FP32). Aucune des deux en INT8.
- Les métriques W2V-BERT ont été recalculées avec exactement les mêmes scripts.
- Configurations : A = N-best du faisceau sans KenLM, pondéré par la probabilité CTC exacte ; S = hypothèses échantillonnées comme dans l'entraînement MWER (48 tirages, 16 distinctes max), pondérées par la probabilité CTC exacte ; B = N-best avec KenLM, pondéré par la probabilité CTC exacte ; C = N-best avec KenLM, pondéré par le score de fusion CTC + KenLM du faisceau.
- Probabilité CTC exacte = somme sur tous les chemins (ctc_loss en double précision), distincte du score approché du faisceau.
- Les N-best ont été obtenus sans élagage d'historique (prune_history=False), comme dans les mesures oracle précédentes. Le décodage réellement soumis élague : son premier résultat est donné à part.

## 4. Benchmark de référence

### Validation (1 000 clips)

| Mesure | B1U général / religieux → composite | W2V-BERT général / religieux → composite |
|---|---|---|
| Glouton | 0,1771 / 0,0491 → 0,2017 | 0,1277 / 0,0399 → 0,1476 |
| Faisceau sans KenLM, top 1 | 0,1750 / 0,0493 → 0,1997 | 0,1259 / 0,0394 → 0,1456 |
| Faisceau avec KenLM, décodage soumis | 0,1329 / 0,0386 → **0,1522** | 0,1084 / 0,0385 → **0,1276** |
| Faisceau avec KenLM, top 1 sans élagage | 0,1370 / 0,0384 → 0,1563 | 0,1083 / 0,0382 → 0,1274 |
| Oracle sans KenLM @2 / 4 / 8 / 16 / 32 | 0,1851 / 0,1720 / 0,1598 / 0,1504 / 0,1447 | 0,1327 / 0,1216 / 0,1118 / 0,1043 / 0,1009 |
| Oracle avec KenLM @2 / 4 / 8 / 16 / 32 | 0,1400 / 0,1297 / 0,1229 / 0,1197 / 0,1191 | 0,1126 / 0,1021 / 0,0946 / 0,0897 / 0,0891 |
| Oracle hypothèses échantillonnées @16 | 0,1630 | 0,1146 |
| MBR sur 16 hypothèses sans référence, sans / avec KenLM | 0,2003 / 0,1566 | 0,1456 / 0,1274 |

### Entraînement (1 000 clips)

| Mesure | B1U composite | W2V-BERT composite |
|---|---|---|
| Glouton | 0,1345 (0,1220 / 0,0249) | 0,0896 (0,0835 / 0,0121) |
| Faisceau sans KenLM, top 1 → oracle@16 | 0,1323 → 0,0876 | 0,0884 → 0,0553 |
| Hypothèses échantillonnées, top 1 → oracle@16 | 0,1345 → 0,1005 | 0,0896 → 0,0623 |
| Avec KenLM, top 1 → oracle@16 (KenLM entraîné sur ces textes) | 0,0605 → 0,0424 | 0,0489 → 0,0330 |

## 5. Analyse du signal MWER (validation)

| Indicateur | A B1U / W2V | S B1U / W2V | B B1U / W2V | C B1U / W2V |
|---|---|---|---|---|
| Hypothèses distinctes | 24,8 / 22,1 | 14,6 / 13,3 | 11,1 / 13,5 | 11,1 / 13,5 |
| Clips avec une hypothèse meilleure que le top 1 | 66,3 % / 58,1 % | 43,4 % / 40,3 % | 46,4 % / 48,8 % | idem B |
| Clips à récompenses différentes | 99,0 % / 96,0 % | 100 % / 99,3 % | 93,1 % / 92,6 % | idem B |
| Écart type des erreurs entre hypothèses | 0,034 / 0,032 | 0,051 / 0,045 | 0,030 / 0,029 | idem B |
| Marge oracle@16, absolue (relative) | 0,049 (24,7 %) / 0,041 (28,4 %) | 0,039 (19,2 %) / 0,033 (22,4 %) | 0,037 (23,4 %) / 0,038 (29,6 %) | idem B |
| Entropie normalisée | 0,77 / 0,67 | 0,36 / 0,36 | 0,56 / 0,55 | 0,39 / 0,41 |
| Probabilité cumulée des meilleures hypothèses | 0,27 / 0,36 | 0,50 / 0,54 | 0,40 / 0,41 | 0,50 / 0,47 |
| Hypothèse de poids max = meilleure | 33,6 % / 42,3 % | 56,7 % / 59,1 % | 44,0 % / 46,4 % | 53,6 % / 51,2 % |
| Spearman poids / erreur | −0,29 / −0,29 | −0,55 / −0,57 | −0,30 / −0,37 | −0,38 / −0,40 |
| Risque attendu (composite) | 0,214 / 0,159 | 0,210 / 0,155 | 0,173 / 0,140 | 0,161 / 0,133 |

Score du faisceau contre probabilité CTC exacte : Spearman 0,90 (A) et 0,96 (B) pour B1U, 0,92 et 0,95 pour W2V-BERT, avec un écart absolu moyen de 0,5 à 0,6 nat. Le score du faisceau est une approximation et ne doit pas servir de poids MWER ; la probabilité exacte est calculable et a été utilisée.

Effet de KenLM :

- Sur la validation, KenLM réduit la diversité (24,8 → 11,1 hypothèses distinctes pour B1U) sans concentrer la probabilité sur de mauvaises hypothèses : avec le score de fusion (C), la masse sur les meilleures hypothèses passe de 0,27 à 0,50.
- Pondérer les hypothèses KenLM par la seule probabilité CTC (B) est incohérent : l'hypothèse de poids max fait 0,167 contre 0,156 pour le top 1 KenLM.
- Sur l'entraînement, KenLM écrase la diversité (6,1 hypothèses distinctes, 79,6 % de clips avec récompenses variées) parce qu'il connaît les phrases. Le risque calculé ainsi ne reflète pas la situation de test.
- L'élagage d'historique du décodeur soumis divise la diversité par deux (11,1 → 5,5 pour B1U) et réduit la marge oracle@16 accessible à 0,014 (9,4 %), contre 0,018 (14,0 %) pour W2V-BERT.

## 6. Diagnostic des erreurs (validation, top 1 avec KenLM, taux par syllabe de référence)

| Catégorie | B1U général | W2V général | B1U religieux | W2V religieux |
|---|---|---|---|---|
| Insertions | 1,87 % | 1,41 % | 0,19 % | 0,10 % |
| Suppressions | 3,28 % | 2,41 % | 0,58 % | 0,75 % |
| Substitutions | 8,65 % | 7,13 % | 2,98 % | 2,83 % |
| dont ton seul (lettres justes) | 3,91 % | 3,49 % | 1,78 % | 1,57 % |
| Erreurs indépendantes des tons | 9,89 % | 7,46 % | 1,98 % | 2,12 % |
| Total | 13,80 % | 10,95 % | 3,76 % | 3,68 % |
| Corrigeable par l'oracle@16 | 2,59 % (ton 1,35, autres 1,24) | 2,93 % (ton 1,54, autres 1,39) | 1,88 % (ton 1,21) | 1,42 % (ton 0,97) |

Confusions tonales les plus fréquentes (général, B1U) : aigu → sans ton 292, sans ton → aigu 274, montant → sans ton 42, montant → aigu 36, sans ton → montant 29. Même profil pour W2V-BERT (262, 241, 36, 30, 30). Le reste est négligeable.

L'écart de B1U sur W2V-BERT vient surtout des erreurs indépendantes des tons (9,9 % contre 7,5 %) et des suppressions, pas des tons. L'oracle corrige à peu près autant d'erreurs tonales que d'erreurs de lettres : on ne peut pas supposer que la marge est uniquement tonale, ni uniquement acoustique.

## 7. Comparaison W2V-BERT contre OmniASR

| Question | Réponse |
|---|---|
| Marge oracle supérieure ? | Plus grande en absolu sans KenLM (0,049 contre 0,041), plus petite avec KenLM par rapport au décodage soumis (0,033 contre 0,038) et en relatif partout |
| Signal plus discriminant ? | Non : Spearman et masse sur les meilleures hypothèses légèrement moins bons (S : −0,55 contre −0,57 ; 0,50 contre 0,54) |
| Meilleure diversité ? | Oui sans KenLM (24,8 contre 22,1), non avec KenLM (11,1 contre 13,5 ; 6,1 contre 8,0 sur l'entraînement) |
| Meilleure séparation des transcriptions correctes ? | Non (hypothèse de poids max correcte 33,6 % contre 42,3 % sans KenLM) |
| Potentiel tonal particulier ? | Non : mêmes confusions, part tonale corrigeable comparable (1,35 % contre 1,54 % en général) |

Comparabilité : mêmes clips, même métrique, même vocabulaire, probabilités hors INT8 pour les deux. Différences : B1U en FP32 et W2V-BERT en BF16 ; réglages KenLM propres à chaque modèle (une mesure B1U avec les réglages W2V-BERT donne la même conclusion : oracle@16 0,1173, 15,0 hypothèses distinctes) ; B1U a vu 276 h dont les données incertaines filtrées, W2V-BERT 138 h.

## 8. Recommandations

| Variante | Décision | Justification |
|---|---|---|
| MWER classique (hypothèses échantillonnées, poids CTC exacts, comme le run W2V-BERT) | **NO-GO** | Profil de signal égal ou un peu moins bon que W2V-BERT, où MWER n'a pas battu le contrôle CTC avec KenLM ; gain attendu dans le bruit ; modèle qui n'est pas notre soumission principale |
| MWER sur N-best KenLM pondéré par la probabilité CTC (B) | **NO-GO** | Pondération incohérente avec la sélection finale (poids max 0,167 contre top 1 0,156) |
| MWER avec fusion KenLM (C) | **NO-GO en l'état**, éventuellement un nouveau diagnostic | Fuite du modèle de langue sur l'entraînement. Seule voie défendable : un KenLM construit par plis (chaque clip décodé avec un 4-gramme qui exclut son pli), puis refaire ce diagnostic sur CPU (environ 20 min, sans GPU) avant toute décision d'entraînement |

## 9. Coût estimé d'un smoke test (si validé malgré tout)

- Vitesse attendue : environ 0,7 s par pas sur une RTX 5060 Ti pour le 300M (0,65 s mesuré en distillation), surcoût MWER négligeable (mesuré +1 % sur W2V-BERT) ; évaluation gloutonne complète environ 1 min 40.
- Smoke test 100 pas, MWER et contrôle en parallèle sur les deux cartes, avec évaluations aux pas 0, 50 et 100, probabilités de validation et KenLM : environ 15 à 20 min d'instance, soit environ 0,10 $.
- Run 2 000 pas avec le même protocole que W2V-BERT : environ 55 min, soit environ 0,27 $, plus 30 min de code pour adapter le script et 20 min de CPU pour un KenLM par plis.

## 10. Fichiers

- phase1_metrics.json : toutes les métriques (audit, réglage KenLM, 6 diagnostics, contrôle de l'élagage, synthèse et recommandations).
- comparatif_w2v_vs_omni.csv : tableau comparatif.
- preserve_sha256.txt : empreintes des fichiers protégés.
- Scripts : audit_omni.py, dump_train_b1u.py, diag_mwer.py, check_prune.py, run_diag_omni.sh dans code/ et sur l'instance dans scripts/ ; résultats bruts sur l'instance dans diag_omni/.
