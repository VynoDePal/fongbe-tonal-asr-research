# Hybride W2V-BERT CTC/AED léger — diagnostic et faisabilité

29/11/2026. Aucun entraînement, aucun checkpoint ni aucune soumission modifiés, aucune donnée externe.
Critère : score Zindi général + 0,5 × religieux (plus bas = meilleur).

## Conclusion

- Le gain apporté par Whisper vient de son score conditionné à l'audio pris dans son ensemble. Son a priori
  textuel seul (audio remplacé par du silence ou par l'audio d'un autre clip) n'apporte rien de plus que KenLM.
- À ensemble de candidats identique (N-best de production), Whisper fait gagner jusqu'à −0,0047. Élargir le
  faisceau ajoute environ −0,0014. Le gain vient donc surtout du reclassement.
- Les trois décodeurs AED étudiés tiennent largement dans les règles de frugalité : +2,5 à +17,6 Mo en INT8
  et +0,009 à +0,053 de RTF sur un thread pour 16 hypothèses, pour une marge disponible de 0,287.
- Le risque principal n'est pas le coût mais l'efficacité : un décodeur posé sur l'encodeur W2V-BERT gelé
  n'accède qu'à l'information acoustique que voit déjà le CTC, alors que Whisper apportait un autre encodeur.

## 1. Origine du signal Whisper

Trois conditions sur les mêmes hypothèses, le même préfixe et le même tokenizer :
audio original, audio d'un autre clip (dérangement fixe), silence de même durée.
Terme « acoustique » = score avec audio − score avec silence, pour chaque hypothèse.
Les contrôles silence et audio permuté sont hors distribution : ils servent d'ordre de grandeur, pas de mesure exacte.

Contrôle : l'écart de log-probabilité sur le préfixe commun est nul (max 1e-5).

### Choix correct entre le top 1 et une alternative du N-best de production (%, 3 590 clips)

Paires qui ne diffèrent que d'un ton (n = 10 063) :

| Zone | Audio | Silence | Audio permuté | Acoustique (audio − silence) |
|---|---|---|---|---|
| Zone modifiée | 53,2 | 49,5 | 49,1 | 64,4 |
| Suffixe | 63,0 | 62,3 | 61,9 | 51,0 |
| EOS | 56,6 | 53,2 | 53,6 | 48,6 |
| Total | 80,7 | 70,3 | 69,6 | 59,6 |

| Paires à un ton | n | Audio | Silence | Acoustique | Fusion du faisceau de production |
|---|---|---|---|---|---|
| Bonne réponse au ton minoritaire | 1 834 | 56,1 | **43,6** | **63,0** | 52,5 |
| Bonne réponse au ton majoritaire | 5 080 | 89,8 | 82,4 | 53,8 | 91,7 |

Contribution moyenne vers la bonne hypothèse (toutes paires) : 4,73 nats avec l'audio = 2,51 (silence) + 2,22 (acoustique).
Sur les tons minoritaires : silence −0,69 nat (l'a priori pousse vers la mauvaise réponse), acoustique +1,93.
Le signe du terme silence et celui du terme acoustique ne concordent que dans 38 % des paires.

Lecture :
- Le suffixe porte une information linguistique : il discrimine autant avec du silence qu'avec l'audio.
- L'information acoustique se concentre dans la zone modifiée, et c'est elle qui aide sur les tons minoritaires.
- **Correction du rapport précédent.** J'y concluais que la probabilité du jeton modifié ne discriminait pas et
  que le signal venait du décodeur autorégressif. En réalité, 97 % des paires à un ton changent la segmentation
  BPE (même nombre de jetons dans la zone modifiée : 2,7 % des paires). Comparer les zones jeton par jeton est
  donc biaisé par la tokenisation. La comparaison audio / silence sur une même hypothèse annule ce biais et
  montre une contribution acoustique réelle.

### Reclassement à ensemble de candidats fixé (réglage sur 1 000 clips, test sur 2 590 clips indépendants)

Production : 0,1335. Δ < 0 = amélioration ; IC 95 % par bootstrap apparié.

| Ensemble | Score ajouté à CTC + KenLM | Critère | Δ vs production [IC 95 %] | Écart oracle récupéré |
|---|---|---|---|---|
| Production (16 hyp.) | Aucun (contrôle re-réglé) | 0,1333 | −0,0003 [−0,0009 ; +0,0003] | 0,7 % |
| Production (16 hyp.) | Whisper, silence | 0,1330 | −0,0005 [−0,0018 ; +0,0007] | 1,3 % |
| Production (16 hyp.) | Whisper, audio permuté | 0,1330 | −0,0006 [−0,0018 ; +0,0007] | 1,4 % |
| Production (16 hyp.) | Terme acoustique seul | 0,1322 | −0,0014 [−0,0025 ; −0,0004] | 3,4 % |
| Production (16 hyp.) | Whisper, audio | 0,1298 | −0,0038 [−0,0053 ; −0,0023] | 9,3 % |
| Production (16 hyp.) | Score du faisceau + Whisper audio | **0,1289** | **−0,0047 [−0,0060 ; −0,0033]** | 11,4 % |
| Faisceau 64 (32 hyp.) | Score du faisceau + Whisper, sélectif | 0,1285 | −0,0050 [−0,0067 ; −0,0033] | 10,4 % |
| W2V 16 + Whisper 8 | Whisper audio | 0,1274 | −0,0061 [−0,0088 ; −0,0031] | 10,3 % |

- L'a priori textuel de Whisper seul ne fait pas mieux que KenLM : une approche A (modèle textuel seul) a peu
  de chances d'aider.
- Le terme acoustique seul donne environ un tiers du gain. Ajouter librement silence et acoustique avec deux
  coefficients redonne exactement le score audio : c'est la combinaison des deux, cohérente dans un même modèle
  conditionné à l'audio, qui est utile. Le signal relève donc de l'interaction entre acoustique et contexte.
- Reclassement sélectif : une marge de faisceau < 2 concerne 66 % des clips, < 0,5 en concerne 31 %. Le gain
  sélectif égale le gain complet, mais le coût est déjà négligeable (voir §2).

## 2. Décodeurs AED sur l'encodeur W2V-BERT (sans second passage acoustique)

Principe (rescoring d'attention de type WeNet) : l'encodeur W2V-BERT tourne une seule fois et produit à la fois
les log-probabilités CTC et la mémoire du décodeur. Le décodeur note le N-best CTC + KenLM en teacher forcing.
Vocabulaire : 36 symboles + 1 jeton `<sos/eos>` partagé (37) ; le blank sert de remplissage.
Projection 1024 → d de la sortie encodeur, couches pre-LN (auto-attention causale, cross-attention, FFN 4d).

Mesures sur 1 thread du CPU de l'instance (Ryzen 7 3800X), poids aléatoires, médiane de 7 répétitions.
Test : 9 407 clips, 21,75 h, durée max 16,2 s (aucun découpage à 20 s), 10,1 caractères/s.

| Config | Paramètres | FP32 | INT8 | GFLOPs (8 s, 16 hyp.) | ms 8 s, 16 hyp. FP32 / INT8 | RTF ajouté INT8, 16 hyp. | RTF ajouté INT8, 4 hyp. |
|---|---|---|---|---|---|---|---|
| 2 × 256 | 2 388 773 | 9,6 Mo | 2,5 Mo | 6,4 | 81 / 67 | 0,009 | 0,003 |
| 4 × 256 | 4 495 653 | 18,0 Mo | 4,6 Mo | 12,7 | 151 / 131 | 0,017 | 0,005 |
| 4 × 512 | 17 379 877 | 69,6 Mo | 17,6 Mo | 45,4 | 509 / 412 | 0,053 | 0,015 |

- Projection mémoire : 0,26 M (d = 256) ou 0,52 M (d = 512) ; embeddings et sortie : 19 k ou 38 k.
- Les clés et valeurs de cross-attention sont calculées une fois par audio : sans ce partage, 4 × 256 passe de
  151 à 269 ms (8 s, 16 hyp.).
- Score CTC exact des 16 hypothèses : RTF ajouté 0,004.
- Système complet le plus lourd : 605,3 + 17,6 Mo ; RTF 0,713 + 0,053 + 0,004 ≈ 0,77. La moyenne réelle est de
  10,8 hypothèses par clip, donc les chiffres à 16 hypothèses sont pessimistes. Mémoire d'exécution ajoutée :
  quelques Mo (poids + clés/valeurs de 1 000 trames au plus).
- INT8 : `quantize_dynamic` sur les `nn.Linear` (22 ou 42 couches) fonctionne avec le pipeline d'export actuel.
  Le gain de vitesse reste modeste (15 à 20 %) car attention et softmax restent en FP32. Il faudra vérifier que
  l'INT8 conserve l'ordre des hypothèses (accord des rangs FP32/INT8) avant tout usage.
- Ces mesures ne remplacent pas le script officiel sur la machine de référence.

Rappel littérature (non revérifié dans cette phase) : dans WeNet, encodeur et décodeur sont entraînés ensemble
(perte CTC + attention) et le rescoring d'attention apporte quelques pourcents relatifs de CER par rapport au
faisceau CTC. Notre cas diffère : encodeur entraîné pour le CTC seul et gelé.

## 3. Protocole proposé

Données et évaluation :
- A et B : entraînement supervisé (cross-entropy, lissage 0,1) sur les mêmes 138 h que W2V-BERT
  (fiables hors validation + Bible hors Juges). Encodeur W2V-BERT gelé, calculé à la volée en BF16 : stocker ses
  sorties demanderait ~51 Go pour 63 Go libres.
- Arrêt et réglage des poids de fusion sur l'échantillon de 1 000 clips de validation ; évaluation finale une seule
  fois sur les 2 590 autres clips. Limite connue : cette validation a déjà servi à choisir les checkpoints et KenLM.
- Risque de décalage : l'encodeur a été entraîné sur ces 138 h, ses sorties y sont plus nettes qu'en validation.
  Garder le masquage temporel (5 %) actif sur l'entrée de l'encodeur gelé pendant l'entraînement du décodeur.

Approches :
- **A — contrôle textuel** : même décodeur 4 × 256 sans cross-attention. Attendu ≈ 0 (Whisper silence n'apporte rien).
- **B — AED, encodeur gelé** : 2 × 256 puis 4 × 256 ; 4 × 512 seulement si 4 × 256 progresse encore.
  Variante gratuite : mémoire prise sur une couche intermédiaire de l'encodeur (même passe), moins spécialisée CTC.
- **C — B + distillation des préférences Whisper** : cibles calculées sur `Train_uncertain` (48 140 clips filtrés,
  données de la compétition) que ni Whisper ni W2V-BERT n'ont vues à l'entraînement, ce qui évite des préférences
  biaisées par la mémorisation. Perte : CE sur les données fiables + KL entre le softmax des scores du décodeur et
  celui des scores Whisper sur chaque N-best. Coût de préparation estimé : ~1,5 h de GPU pour le N-best W2V-BERT,
  ~1,6 h pour le scoring Whisper (0,12 s/clip).
- MWER ou classement par paires seulement si la CE donne déjà un gain confirmé.

## 4. Proposition de smoke test (à valider)

1. Tests unitaires CPU : score avec et sans partage des clés/valeurs identiques ; masque causal (aucune fuite du
   futur) ; somme des log-probabilités = score de séquence ; accord des rangs FP32/INT8 sur 100 N-best.
2. B-4×256 sur le GPU 0 et A-4×256 sur le GPU 1, en parallèle : 1 500 pas, encodeur gelé, AdamW lr 1e-3, warmup 500,
   lots de 90 s d'audio. Évaluation aux pas 500, 1 000, 1 500 : perte et précision par jeton sur les 1 000 clips,
   puis reclassement du N-best de production (validation croisée 5 plis sur les 1 000 clips).
3. Critères pour poursuivre : la perte de B passe nettement sous celle de A (preuve qu'il utilise l'acoustique) et
   le reclassement B gagne au moins 0,001 sur le contrôle re-réglé avec un IC qui exclut zéro. Le plafond indicatif
   est Whisper à −0,0047 sur le même ensemble de candidats.
4. Coût estimé : ~1 h de GPU (~0,30 $), aucune modification de checkpoint ni de soumission.

## Fichiers

- `signal_holdout.json` / `signal_holdout.csv` : décomposition, contrôles et reclassement.
- `feasibility.json` : paramètres, tailles, FLOPs et temps CPU des trois décodeurs.
- Scripts : `code/aed_wscore_cond.py`, `code/aed_signal_analyze.py`, `code/aed_feasibility.py`, `code/run_aed_diag.sh`.
- Sur l'instance : `/workspace/zindi/diag_aed/` (scores Whisper silence et audio permuté sur toute la validation).
