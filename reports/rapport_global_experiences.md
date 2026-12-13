# Rapport des expériences — Zindi « Frugal Tonal ASR for Fongbe »

État au 1er décembre 2026. Clôture de la compétition : 13 décembre 2026.

## 1. Résumé

- **Meilleure soumission : avg70_kdsel, score public 0,076999.** Frugalité mesurée avec le script officiel : 960,8 Mo, RTF 0,802 sur un thread, 1,51 Go de RAM. Conforme.
- **Progression du score public** : b1u_lm 0,0935 → b1u_full 0,0931 → combo_full 0,0861 → w2v_full 0,0800 → w2v_kdsel 0,0787 → avg70_kdsel 0,0770.
- **Ce qui a marché** : changer d'encodeur (w2v-BERT 2.0), un KenLM 5-gramme sur toutes les transcriptions autorisées, une vérification sélective des passages incertains par un second modèle (KD INT8), puis des étiquettes corrigées sur les données incertaines, combinées à une moyenne des poids.
- **Ce qui n'a pas marché** : toutes les tentatives d'apprendre au système à mieux choisir dans son propre N-best (trois MWER, OTC, CR-CTC, Mini-AED, Joint CTC/Attention, sondes de couches, encodeur tonal, reclasseur LightGBM).
- **Limite structurelle** : sur la validation, la meilleure des 16 hypothèses ferait environ 0,090, contre 0,129 pour le choix actuel. La bonne transcription est souvent dans le N-best, mais aucun score déployable ne sait la reconnaître de façon fiable. Seuls des modèles acoustiques indépendants (CTC 1B, Whisper, KD) apportent un signal, et seul KD tient dans le budget de frugalité.
- La validation interne a bien prédit le public : w2v_kdsel −0,00135 attendu, −0,00127 obtenu ; avg70_kdsel environ −0,0014 attendu, −0,00169 obtenu.

## 2. Cadre

- **Règles** : données de la compétition uniquement ; poids totaux ≤ 1 000 Mo (modèle de langue compris) ; RTF ≤ 1 sur un seul cœur CPU ; RAM ≤ 2 Go ; hors ligne. Seul le top 20 est vérifié, le classement n'en dépend pas.
- **Données** : Train_reliable 50 410 clips, Train_religious 17 071, Train_uncertain 69 425 (197,9 h, protocoles p1, p2, p3), Test 9 407.
- **Validation interne** : 3 590 clips (2 396 généraux `recommended_validation`, 1 194 religieux du livre des Juges). Réglage sur 1 000 clips (`nb_1000`), test sur les 2 590 autres, bootstrap apparié.
- **Critère interne** : score général + 0,5 × score religieux (formule Zindi par groupe, poids racine de la longueur). Plus bas = meilleur.
- Zindi a changé sa formule de score en cours de compétition : b1u_lm est passé de 2,796 à 0,0935.

## 3. Soumissions

| Soumission | Système | Score public | Frugalité (taille / RTF / RAM) |
|---|---|---|---|
| b1, b1u | OmniASR CTC 300M v2 affiné (puis + incertaines), INT8, glouton | anciennes, avant les modèles de langue | — |
| b1u_lm | B1U + KenLM A_4 | 0,093456 (2,796 ancienne formule) | 365,8 Mo / 0,448 / 1,31 Go |
| b1u_full | B1U + KenLM FULL_4 | 0,093135 | — |
| combo_full | CTC caractères B1U + tête syllabique + n-grammes | 0,086110 | 732 Mo / 0,896 / 1,34 Go |
| w2v_full | w2v-BERT INT8 + KenLM FULL_5 | 0,079954 | 606,3 Mo / 0,741 / 1,48 Go |
| w2v_kdsel (candidat) | w2v_full + vérification KD INT8 sélective | 0,078688 | 960,8 Mo / 0,824 / 1,52 Go |
| w2v_kdsel hybride | sortie de production sauf tranches changées par KD | 0,078842 | non mesurée |
| **avg70_kdsel** | **avg70 INT8 + FULL_5 + vérification KD** | **0,076999** | **960,8 Mo / 0,802 / 1,51 Go** |

## 4. Modèles acoustiques entraînés

| Modèle | Base et données | Résultat | Statut |
|---|---|---|---|
| B1 | OmniASR CTC 300M v2, fiables + Bible | INT8 354 Mo | remplacé |
| B1U | B1 + 48 139 incertaines filtrées, 6 000 pas | glouton 0,1710 / 0,0507 | base de b1u_lm, b1u_full, combo |
| Professeur LLM | omniASR_LLM_300M_v2, repris sur incertaines filtrées | pseudo-étiquetage | remplacé |
| KD | 300M distillé du professeur | glouton 0,1621 / 0,0483 ; pas mieux que B1U avec KenLM | **vérificateur INT8 des soumissions kdsel** |
| Tête syllabique (syl, syl2, syl3) | vocabulaire de syllabes tonales, prolongations, arrêt anticipé | combinée au CTC caractères dans combo_full | remplacée |
| CTC 1B | omniASR_CTC_1B_v2, 25 000 pas, arrêt anticipé | meilleur vérificateur (−0,0039) | trop gros (3,7 Go), non déployable |
| w2v-BERT 2.0 | 600M, fiables + Bible, 18 000 pas | 0,1317 avec KenLM ; glouton 0,1498 | base de toutes les meilleures soumissions |
| w2vu | w2v-BERT + incertaines filtrées (textes d'origine), 6 000 pas | ≈ 0,135 | moins bien, abandonné |
| Whisper medium | affiné 23 000 pas | 0,1553 en faisceau | utile seulement comme rescoreur |
| w2vc12 | w2v-BERT + 44 541 incertaines réétiquetées, 6 000 pas | 0,13235 vs 0,13338 (−0,0010, n.s.) | général meilleur, religieux en recul |
| **avg70** | **0,7 × w2v-BERT + 0,3 × w2vc12** | **0,13047, −0,0029 [−0,0045 ; −0,0012]** ; INT8 0,13064 | **modèle des soumissions avg70** |

## 5. Modèles de langue et décodage

- KenLM sur les mots, 3 à 5-grammes : A (transcriptions d'entraînement, sans la validation), AU, SA, et FULL (y compris la validation, réservé au test). FULL_5 sert dans toutes les soumissions w2v, avec α 0,5, β 0,5, faisceau 32.
- N-grammes de syllabes (dont une version FULL pour combo_full) : utiles pour la tête syllabique, sans effet en reclassement de w2v-BERT.
- Export INT8 dynamique : convolutions ponctuelles réécrites en couches linéaires, attention relative réécrite pour éviter le tenseur T × T × d. Perte de qualité négligeable.
- Les longs audios sont transcrits par tranches de 20 s.
- `decode()` de pyctcdecode élague l'historique du faisceau, contrairement à `decode_beams` : écart d'environ 0,00015 sur la validation.

## 6. Pistes pour mieux choisir dans le N-best

| Piste | Résultat principal | Verdict |
|---|---|---|
| Analyse du N-best de w2v-BERT | oracle sur 16 hypothèses ≈ 0,093 vs 0,134 en production | constat de départ |
| MWER sur w2v-BERT (2 000 pas, contrôle CTC) | pas de gain robuste avec KenLM | NO-GO |
| Diagnostic MWER sur OmniASR 300M | signal moins discriminant que w2v-BERT ; fuite de KenLM sur l'entraînement | NO-GO |
| OTC et CR-CTC | essais courts sans gain | abandonnés |
| MBR, agrégation de couches, n-gramme de syllabes en reclassement | aucun gain | abandonnés |
| Whisper comme évaluateur du N-best | −0,004 à −0,006, significatif ; ≈ 10 % de l'écart à l'oracle ; signal = interaction audio et contexte | non déployable |
| Mini-AED 4 × 256 sur encodeur gelé | −0,0005 [−0,0013 ; +0,0003] | NO-GO |
| Sondes linéaires sur les couches de w2v-BERT | au mieux 49 % de bons choix sur les paires difficiles | NO-GO |
| Joint CTC/Attention avec dégel | légère dégradation | NO-GO |
| Mini Tone Encoder (F0, mel, LightGBM) | 52,7 % de bons choix (hasard 50 %) | NO-GO |
| Analyse des erreurs ton par ton | confusions surtout entre ton haut et absence de ton | diagnostic |
| Reclassement par d'autres modèles CTC | C1B −0,0039, KD −0,0025, B1U −0,0010, B1U + Whisper −0,0047 | base de la vérification KD |
| **Vérification sélective KD INT8** (30 % de l'audio, marge ≤ 0,457) | −0,00135 vs production réelle ; public −0,00127 | **GO, soumis** |
| Hybride kdsel | −0,0002 n.s. ; public +0,00015 | sans intérêt |
| Vérification KD avec avg70 | −0,0013 en plus d'avg70 ; seuil inchangé | **GO, soumis** |
| MWER sur incertaines depuis avg70 (500 pas, contrôle) | +0,0003 vs avg70 ; −0,0005 n.s. vs contrôle ; moyenne avec avg70 sans effet | NO-GO |
| Reclasseur LightGBM (LambdaRank, CV par locuteur) | −0,0001 [−0,0007 ; +0,0007] vs avg70 + KD | NO-GO |

## 7. Données incertaines

- Textes bruités : écart médian de 0,26 entre B1 et le texte fourni, 0,125 sans les tons. La moitié du désaccord porte sur les tons.
- **Textes d'origine (w2vu)** : ≈ 0,135, moins bien que w2v-BERT.
- **Réétiquetage guidé** : N-best de w2v-BERT en FP32 avec KenLM A_5 sur les 69 425 clips, score CTC 1B (jamais entraîné sur ces clips), bonus de proximité au texte fourni.

| Bonus (nats / syllabe) | Texte fourni gardé | Production | Autre hypothèse | Écart moyen au texte fourni |
|---|---|---|---|---|
| 0 | 0,8 % | 58,5 % | 41,3 % | 0,282 |
| 6 | 3,7 % | 27,2 % | 69,7 % | 0,246 |
| 12 | 18,6 % | 18,0 % | 64,0 % | 0,208 |
| 25 | 75,6 % | 6,8 % | 18,3 % | 0,067 |

- Retenu : bonus 12, marge ≥ 2, écart ≤ 0,4, durée ≤ 30 s, soit 44 541 clips (125,8 h) → w2vc12, puis avg70.
- KenLM n'a pas été reconstruit avec ces textes : environ 80 % viennent du N-best du modèle lui-même, ce qui renforcerait ses propres erreurs.

## 8. Infrastructure et incidents

- Instance Vast.ai 62497782 (2 × RTX 5060 Ti, 32 Go de RAM). Passée à « Expired » le 27 novembre, puis hors ligne le 29 novembre. Le support a été contacté deux fois et a écrit à l'hôte.
- Le 29 novembre, 14 processus INT8 en parallèle ont saturé la RAM. Corrigé avec 6 processus recyclés et une mesure du RTF sur un cœur physique libre.
- La mesure officielle de frugalité demande `--allow-network` dans le conteneur (pas de `unshare`).
- Ménage du 1er décembre : 62 Go d'expériences closes supprimés ; 69 Go libres. Les 20 fichiers protégés ont gardé leurs empreintes.

## 9. Enseignements

1. Le choix de l'encodeur a pesé plus que tout le reste : w2v-BERT a gagné environ 0,006 public sur la meilleure combinaison OmniASR.
2. Les gains de sélection viennent d'un second modèle acoustique indépendant ; les scores dérivés du même modèle ou du texte seul n'apportent rien.
3. Les données bruitées ne servent qu'une fois corrigées, et le gain passe mieux par une moyenne de poids que par le modèle repris seul.
4. Reprendre l'entraînement depuis un modèle moyenné l'éloigne de ce point : il vaut mieux reprendre depuis un modèle entraîné, puis moyenner.
5. La validation 1 000 / 2 590 avec bootstrap est fiable : elle a prédit chaque résultat public à 0,0004 près.

## 10. Recommandations

- **Sélection finale sur Zindi avant le 13 décembre : avg70_kdsel**, avec w2v_kdsel en seconde si deux choix sont possibles. Les deux ont une frugalité mesurée et conforme.
- Dernière piste raisonnable : reprendre w2vc12 en suréchantillonnant la Bible, puis refaire la moyenne avec w2v-BERT (≈ 3 h de GPU, gain incertain).
- Déconseillé : Qwen3-ASR-0.6B (≈ 0,9 milliard de paramètres, aucune langue africaine, budget de taille et de RTF dépassé, même famille que Whisper qui a fait 0,1553).
- Avant d'arrêter l'instance : supprimer le jeton Hugging Face dans `/root/.cache/huggingface`.

## 11. Fichiers

- Soumissions : `submissions/` (dont `avg70_kdsel/submission_avg70_kdsel.csv`).
- Rapports détaillés : `reports/` (Whisper, AED, Joint, sondes, encodeur tonal, phase 1 MWER).
- Sur l'instance : `diag_ens/` (vérification KD, reclasseur), `diag_unc/` (étiquettes et évaluations), `runs/w2vavg70`, `system_w2vavg70_full`, `system_kd_sel`.

