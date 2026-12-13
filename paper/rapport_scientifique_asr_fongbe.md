# Reconnaissance automatique de la parole tonale du fongbe sous contrainte de frugalité : expériences du Frugal Tonal ASR Challenge (Zindi)

**Auteur :** VynoDePal (Kevyn Odjo), avec l'assistance de Codex  
**Période couverte :** 24 novembre au 11 décembre 2026  
**Version :** 13 décembre 2026

---

## Résumé

Ce document rend compte de toutes les expériences menées pour le *Frugal Tonal ASR Challenge for Fongbe* de Zindi. Le but de la compétition est de transcrire automatiquement le fongbe (fɔ̀ngbè), langue tonale du Bénin, en conservant les tons, avec un système qui tourne hors ligne sur un seul cœur CPU, avec au plus 1 000 Mo de poids et 2 Go de mémoire.

Le résultat principal est un système frugal à deux modèles CTC : un w2v‑BERT 2.0 affiné avec InterCTC et Self‑Conditioned CTC, et FonW2V, un wav2vec 2.0 de 300 M de paramètres dont nous avons poursuivi le pré‑entraînement auto‑supervisé sur 491 h de fongbe. Le système choisit sa transcription dans l'union de leurs listes d'hypothèses. Il obtient **0,068408** au classement public Zindi, contre **0,093456** pour notre première soumission avec modèle de langue, soit une baisse de 27 % de l'erreur. Il respecte toutes les contraintes de frugalité : 965 Mo, facteur temps réel 0,903, 1,55 Go de mémoire.

Nous documentons aussi de nombreux échecs, qui forment l'essentiel des expériences. Toutes les tentatives d'apprendre au modèle à mieux choisir dans sa propre liste d'hypothèses ont échoué : trois essais MWER, DPO tonal, OTC, CR‑CTC, mini‑décodeur à attention, Joint CTC/Attention, sondes de couches, encodeur tonal indépendant, reclasseur LightGBM et MBR. Il en va de même pour les tentatives de compression lourde : SVD, distillation vers des modèles plus petits et LLM factorisé. Le principal enseignement est que les gains de sélection viennent presque exclusivement d'un **second modèle acoustique indépendant**. Les scores dérivés du même modèle ou du seul texte n'apportent rien de mesurable.

---

## 1. Introduction

### 1.1 Le problème

Le fongbe s'écrit avec l'alphabet latin, trois lettres spécifiques (ɖ, ɛ, ɔ) et des diacritiques tonals : ton haut (á), ton bas (à), ton montant (ǎ). Une erreur de ton change souvent le sens du mot. Les modèles de reconnaissance multilingues pré‑entraînés ont vu très peu de fongbe et n'écrivent pas les tons sans affinage.

La compétition ajoute une contrainte forte : le système complet, de l'audio à la transcription tonale, doit tenir dans 1 000 Mo (modèle de langue compris), traiter l'audio au moins aussi vite que sa durée sur un seul cœur CPU et utiliser au plus 2 Go de mémoire, sans GPU ni réseau.

### 1.2 Questions de recherche

1. Quel encodeur pré‑entraîné donne la meilleure transcription tonale une fois affiné et quantifié pour le CPU ?
2. Comment tirer parti de données dont les tons sont incertains, puis de données externes ?
3. La bonne transcription figure souvent parmi les hypothèses du décodage en faisceau : peut‑on mieux la choisir ?
4. Quelles techniques de compression et de calcul permettent de rester sous les limites de frugalité sans perdre en qualité ?

### 1.3 Périmètre

Ce document couvre uniquement les travaux menés pour la compétition, du 24 novembre au 11 décembre 2026 : données, modèles, décodage, soumissions et mesures de frugalité.

---

## 2. Données

### 2.1 Données utilisées

| Ensemble | Clips | Remarque |
|---|---|---|
| Train_reliable | 50 410 | transcriptions vérifiées par un second annotateur |
| Train_religious | 17 071 | lectures de la Bible par un seul lecteur |
| Train_uncertain | 69 425 (197,9 h) | tons incertains, trois protocoles d'annotation |
| Test | 9 407 | transcriptions cachées |
| JML‑fon‑speech‑v1, partie transcrite (externe) | 14 213 | ajoutée à partir du 2 décembre |
| JML‑fon‑speech‑v1, partie non transcrite (externe) | ≈ 208 h | pseudo‑étiquetage automatique |

Au final, l'entraînement acoustique des derniers modèles utilise environ **359 h** (154 224 énoncés). Le pré‑entraînement auto‑supervisé de FonW2V utilise environ **491 h** d'audio, sans les voix de validation, sans le livre biblique réservé et sans l'audio de test.

Jusqu'au 1er décembre, toutes les expériences n'utilisent que les données de la compétition. Les données JML ont été ajoutées après la mise à jour des règles, qui autorise les jeux de données publics sous licence permettant l'usage commercial, à condition de les déclarer avant la clôture. JML‑fon‑speech‑v1 est sous licence CC‑BY‑4.0 et a été déclaré le 13 décembre. Aucun audio de test n'a servi à l'entraînement, aucune transcription n'a été corrigée à la main et aucun texte biblique autre que Train_religious n'a été utilisé.

### 2.2 Partition interne

- **Validation** : 3 590 clips, dont 2 396 « généraux » (colonne recommended_validation de Train_reliable, voix jamais entendues) et 1 194 « religieux » (livre des Juges, JDG).
- **Réglage** : 1 000 de ces clips servent à choisir les hyperparamètres de décodage (α, β, seuils, poids).
- **Test interne** : les 2 590 autres clips, sur lesquels nous mesurons les gains.
- **Confirmation** : un sous‑ensemble de 1 065 clips a été réservé pendant les études sur le N‑best pour une confirmation finale.
- **val_check** : 200 énoncés (26,8 min) utilisés par le script officiel de frugalité.

---

## 3. Métriques et protocole

### 3.1 Métriques

- **Métrique officielle** : un taux d'erreur sur les syllabes (lettres **et** ton), pondéré par la racine du nombre de syllabes de chaque énoncé. Plus bas = meilleur. Zindi a changé sa formule en cours de compétition : notre soumission b1u_lm est passée de 2,796 à 0,0935.
- **Critère interne** : score général + 0,5 × score religieux, appelé « composite » dans la suite.

### 3.2 Comparaisons

Toute comparaison entre deux systèmes est faite sur les mêmes clips, avec un **bootstrap apparié** (1 000 tirages). Nous rapportons l'écart Δ (négatif = amélioration), son intervalle de confiance à 95 % et la proportion de tirages sans gain (notée p). Un gain est dit **robuste** quand l'intervalle exclut zéro.

### 3.3 Frugalité

Chaque soumission candidate est mesurée avec le script officiel measure_frugality.py : 200 énoncés, un seul cœur CPU, toutes les bibliothèques limitées à un thread, réseau coupé. Les limites sont 1 000 Mo de poids (modèle de langue compris), un facteur temps réel (RTF) inférieur ou égal à 1 et 2 Go de mémoire maximale.

### 3.4 Règles de prudence

- Les modèles de langue de réglage (A_4, A_5, AJ_5) n'utilisent jamais les clips de validation. Les versions « FULL » qui les incluent ne servent qu'à transcrire le test.
- Les checkpoints et soumissions existants ont été protégés par empreintes SHA‑256 et vérifiés avant chaque nettoyage.
- Un écart non significatif n'est jamais présenté comme une amélioration.

---

## 4. Expériences et résultats

### 4.1 Chronologie des soumissions

| Date | Soumission | Système | Score public | Taille / RTF / mémoire |
|---|---|---|---:|---|
| 25 nov. | b1, b1u | OmniASR CTC 300M v2 affiné (+ incertaines filtrées), INT8, glouton | ancienne formule | 354 Mo / 0,47 / 1,29 Go |
| 25 nov. | b1u_lm | B1U + KenLM 4‑grammes (A_4) | 0,093456 | 366 Mo / 0,45 / 1,31 Go |
| 26 nov. | b1u_full | B1U + KenLM FULL_4 | 0,093135 | 366 Mo / 0,47 / 1,32 Go |
| 26 nov. | combo_full | CTC caractères + tête syllabique + n‑grammes | 0,086110 | 732 Mo / 0,90 / 1,34 Go |
| 27 nov. | w2v_full | w2v‑BERT 2.0 INT8 + KenLM FULL_5 | 0,079954 | 606 Mo / 0,74 / 1,48 Go |
| 30 nov. | w2v_kdsel | + vérification sélective par KD INT8 | 0,078688 | 961 Mo / 0,82 / 1,52 Go |
| 30 nov. | w2v_kdsel hybride | variante | 0,078842 | — |
| 1er déc. | avg70_kdsel | moyenne de poids avg70 + KD | 0,076999 | 961 Mo / 0,80 / 1,51 Go |
| 2 déc. | avg70_xsel | avg70 + vérification XLS‑R INT8 | 0,076267 | 961 Mo / 0,84 / 1,50 Go |
| 2 déc. | jml_xsel | w2v‑BERT + clips JML + KenLM avec textes JML | 0,073894 | 964 Mo / 0,81 / 1,52 Go |
| 3 déc. | jml_pl_xsel | + pseudo‑étiquettes des 208 h JML | 0,073765 | 964 Mo / 0,79 / 1,52 Go |
| 3 déc. | jml_avg30_xsel | moyenne de poids a30 | 0,073352 | 964 Mo / 0,81 / 1,52 Go |
| 4 déc. | jml_sc_xsel | w2v‑BERT InterCTC + Self‑Conditioned CTC | 0,072931 | 964 Mo / 0,83 / 1,53 Go |
| 4 déc. | jml_sc2_xsel | prolongement w2vsc2 | 0,071009 | 964 Mo / 0,82 / 1,52 Go |
| 5 déc. | jml_avg3h_xsel | moyenne a3h (SC‑CTC + syllabes) | 0,069647 | 964 Mo / 0,86 / 1,52 Go |
| 8 déc. | w2vclean_xsel | finition sur données vérifiées | 0,069236 | 964 Mo / 0,87 / 1,53 Go |
| 10 déc. | union_fw4 | union a3h + FonW2V | 0,068860 | 965 Mo / 0,90 / 1,55 Go |
| 10 déc. | **union_wcl_fw4** | **union w2vclean + FonW2V** | **0,068408** | **965 Mo / 0,90 / 1,55 Go** |

Ces systèmes ont utilisé 21 soumissions sur les 100 autorisées. La validation interne a généralement bien prédit le sens et l'ordre de grandeur des écarts publics (§ 5.3).

### 4.2 Modèles acoustiques de première génération

| Modèle | Base et données | Résultat | Verdict |
|---|---|---|---|
| B1 | OmniASR CTC 300M v2, fiables + Bible | INT8 354 Mo | remplacé |
| B1U | B1 + 48 139 incertaines filtrées, 6 000 pas | glouton : 0,1710 (général) / 0,0507 (religieux) | base des trois premières soumissions |
| Professeur LLM | omniASR_LLM_300M_v2 | pseudo‑étiquetage | remplacé |
| KD | 300M distillé du professeur | glouton 0,1621 / 0,0483 | vérificateur jusqu'au 1er déc. |
| Tête syllabique | vocabulaire de syllabes tonales | utile seulement combinée au CTC caractères | remplacée |
| CTC 1B | omniASR_CTC_1B_v2, 25 000 pas, arrêt anticipé | meilleur vérificateur de la période (−0,0039) | trop gros (3,7 Go) |
| **w2v‑BERT 2.0** | 600 M, fiables + Bible, 18 000 pas | 0,1317 avec KenLM, 0,1498 glouton | **base de toutes les soumissions suivantes** |
| Whisper medium | affiné 23 000 pas | 0,1553 en faisceau | utile seulement pour reclasser |
| XLS‑R 300M | affiné, puis prolongé à 8 000 pas | 0,1376 puis 0,1324 avec KenLM | **vérificateur des soumissions « xsel »** |

**Constat le plus important de cette période.** Le changement d'encodeur, d'OmniASR 300M vers w2v‑BERT 2.0, a fait plus que toutes les autres améliorations combinées de cette période : −0,0062 au classement public (0,0861 → 0,0800).

Un problème pratique de frugalité est aussi apparu : la première version INT8 de B1 utilisait 3,26 Go de mémoire. Une réécriture du chargement l'a ramenée à 1,29 Go sans changer les sorties.

### 4.3 Modèles de langue et décodage

- **KenLM sur les mots.** Le 5‑grammes sur toutes les transcriptions autorisées a été la deuxième source de gain : 0,0935 → 0,0931 pour B1U seul, puis base de toutes les soumissions w2v‑BERT (α 0,5, β 0,5, faisceau 32).
- **N‑grammes de syllabes.** Utiles pour la tête syllabique de combo_full, sans effet pour reclasser w2v‑BERT.
- **Export INT8 dynamique.** Les convolutions ponctuelles ont été réécrites en couches linéaires et l'attention relative réécrite pour éviter un tenseur T × T × d. Perte de qualité négligeable.
- **Variantes de KenLM (5 décembre).** Ajouter les incertaines réétiquetées (LAJU) dégrade le système complet : +0,0015, intervalle [+0,0004 ; +0,0027]. Ajouter aussi les pseudo‑étiquettes (LAJUP) : +0,0006, non significatif. Explication probable : ces textes viennent en grande partie du modèle lui‑même, ce qui renforce ses propres erreurs.
- **Pénalité sur le symbole blanc CTC** : aucun gain (+0,00007).

### 4.4 Le problème central : la bonne transcription est dans la liste, mais n'est pas choisie

Le décodage en faisceau produit jusqu'à 16 hypothèses par tranche d'audio. Sur la validation, la meilleure des 16 hypothèses, si on savait la reconnaître (oracle@16), donnerait environ **0,090**, contre 0,129 pour le choix réel. L'écart est énorme ; **59 %** de cet écart porte uniquement sur les tons.

| Oracle (test interne, avg70) | Composite |
|---|---:|
| Choix de production | 0,1307 |
| Oracle limité aux tons | 0,1063 |
| Oracle@16 complet | 0,0902 |

Une grande partie du projet a cherché à exploiter cet écart. Le tableau suivant résume ces tentatives.

| Piste | Idée | Résultat principal | Verdict |
|---|---|---|---|
| MWER sur w2v‑BERT (2 000 pas, contrôle CTC) | entraîner directement à minimiser l'erreur attendue sur le N‑best | pas de gain robuste avec KenLM face au contrôle | échec |
| Diagnostic MWER sur OmniASR 300M | même idée sur un autre modèle | signal moins discriminant ; fuite de KenLM sur l'entraînement | échec |
| OTC et CR‑CTC | régularisations récentes du CTC | essais courts sans gain | échec |
| MBR, agrégation de couches | choisir l'hypothèse « consensuelle » | MBR −0,0011 (p = 0,055) ; avec filtre XLS‑R −0,0002 | échec |
| Whisper medium comme évaluateur | score autorégressif de chaque hypothèse | −0,004 à −0,006, significatif, ≈ 10 % de l'écart à l'oracle | **réussi, mais trop lourd** |
| Mini‑décodeur à attention 4 × 256 sur encodeur gelé | reproduire le signal de Whisper à petit coût | −0,0005 [−0,0013 ; +0,0003] | échec |
| Sondes linéaires sur les couches de w2v‑BERT | les tons sont‑ils encodés en interne ? | au mieux 49 % de bons choix sur les paires difficiles | échec |
| Joint CTC/Attention avec dégel progressif | intégrer le décodeur à l'entraînement | légère dégradation | échec |
| Encodeur tonal indépendant (F0, mel, LightGBM) | mesurer la hauteur de la voix directement | 52,7 % de bons choix (hasard : 50 %) | échec |
| Reclasseur LightGBM (LambdaRank) | apprendre à combiner les scores | −0,0001 [−0,0007 ; +0,0007] | échec |
| MWER sur les incertaines depuis avg70 (500 pas) | nouvelles données, risque mieux réparti | +0,0003 vs avg70 ; −0,0005 non significatif vs contrôle | échec |
| DPO tonal (paires ne différant que par le ton) | contraste tonal explicite | +0,0008 vs avg70 ; le contrôle CTC fait −0,0010 | échec |
| Tête transducteur hybride sur l'encodeur avg70 (2 000 pas) | modèle d'alignement plus riche | glouton +0,0036 [+0,0009 ; +0,0064] vs CTC | échec |

**Interprétation.** Les scores tirés du modèle principal (ses propres probabilités, ses couches internes, un décodeur greffé sur son encodeur gelé) ne contiennent pas l'information qui distingue la bonne hypothèse. Le texte seul non plus : les n‑grammes ne voient pas l'audio. Seuls des modèles qui **réécoutent l'audio avec un autre encodeur** (Whisper, CTC 1B, KD, XLS‑R, FonW2V) apportent un signal utile. La suite du projet a donc cherché le meilleur second modèle qui tienne dans le budget de frugalité.

### 4.5 Ce qui a marché : la vérification sélective par un second modèle

**Principe.** Le modèle principal décode tout l'audio. Pour chaque tranche, on mesure l'écart de score entre ses deux meilleures hypothèses. Seules les tranches à faible écart (incertaines) sont réécoutées par un second modèle CTC, qui calcule la probabilité exacte de chaque hypothèse. La transcription finale maximise une combinaison des deux scores et du modèle de langue.

| Variante | Δ sur le test interne | Score public |
|---|---|---:|
| KD INT8, 30 % de l'audio | −0,0013 | 0,078688 (vs 0,079954) |
| KD avec avg70 | −0,0013 en plus de la moyenne de poids | 0,076999 |
| XLS‑R INT8 à la place de KD | −0,0009 [−0,0017 ; −0,0000] vs KD | 0,076267 |

XLS‑R a remplacé KD et est resté le vérificateur de toutes les soumissions jusqu'au 8 décembre.

### 4.6 Données incertaines, données externes et pseudo‑étiquettes

**Textes bruités de Train_uncertain.** L'écart médian entre B1 et le texte fourni était de 0,26, et encore 0,125 sans les tons : la moitié du désaccord porte sur les tons.

| Expérience | Résultat | Verdict |
|---|---|---|
| w2v‑BERT + incertaines avec leurs textes d'origine (w2vu) | +0,0019 (non significatif) | échec |
| Réétiquetage guidé : N‑best de w2v‑BERT, score du CTC 1B, bonus de proximité au texte fourni (12 nats/syllabe), marge ≥ 2 → 44 541 clips, 125,8 h | w2vc12 −0,0010 (non significatif) | modèle seul insuffisant |
| **Moyenne de poids 0,7 × w2v‑BERT + 0,3 × w2vc12 (avg70)** | **−0,0029 [−0,0045 ; −0,0012]** | **réussi** |
| avg70 en INT8 | −0,0029 [−0,0048 ; −0,0007] | gain conservé |

**Données JML (à partir du 2 décembre).**

| Expérience | Résultat (système complet, test interne) | Verdict |
|---|---|---|
| avg70 repris avec 14 213 clips JML, 6 000 pas, KenLM avec textes JML | −0,0019 (p = 0,083), non significatif | soumis, public −0,0024 |
| XLS‑R repris avec JML comme vérificateur | +0,0004 [+0,0000 ; +0,0007] | échec, ancien XLS‑R gardé |
| Pseudo‑étiquetage des 208 h JML non transcrites (w2vpl) | −0,0015 (p = 0,06) | soumis, public −0,0001 |
| Moyennes w2vpl + w2vjml (a30, a50, a70) | a30 −0,0008 n.s. vs w2vjml | a30 soumis, public −0,0004 |
| Second pseudo‑étiquetage avec a3h (marge ≥ 2 : 80,8 h) + 12 000 pas | +0,0007 à +0,0012, non significatif | échec |
| Moyennes de ces modèles avec a3h | glouton −0,0024 significatif ; système −0,0007 n.s. | échec |

**Lecture.** Les données bruitées ne servent qu'une fois corrigées, et leur bénéfice passe mieux par une moyenne de poids que par le modèle repris seul. Les pseudo‑étiquettes en grande quantité ont apporté des gains de plus en plus faibles.

### 4.7 InterCTC + Self‑Conditioned CTC : le second gain structurel

**Méthode.** Nous avons réentraîné w2v‑BERT 2.0 depuis le modèle de base sur toutes les données (environ 359 h), avec arrêt anticipé. Aux couches 8, 12, 16 et 20, la tête CTC produit une prédiction intermédiaire. Cette prédiction reçoit une perte auxiliaire (poids 0,3), puis sa distribution est réinjectée dans le réseau. Les couches suivantes peuvent ainsi corriger les erreurs des précédentes.

| Modèle | Δ système complet | Score public |
|---|---|---:|
| w2vsc (pas 28 000) vs a30 | −0,0016 (n.s.) | 0,072931 |
| **w2vsc2 (prolongé, pas 34 000) vs w2vsc** | **−0,0032 [−0,0055 ; −0,0011]** | **0,071009** |
| w2vsc3 (second prolongement) vs w2vsc2 | +0,00003 (n.s.) | — |
| Tête de syllabes sans ton + caractères (sch) vs w2vsc2 | glouton −0,0022 significatif ; avec KenLM −0,0008 n.s. | — |
| **Moyenne a3h (w2vsc2, w2vsc3, sch) vs w2vsc2** | −0,0013 (n.s.) ; glouton −0,0023 significatif | **0,069647** |

Le prolongement de w2vsc a donné le plus grand gain robuste de cette période. L'idée « à la japonaise » d'une couche syllabes et d'une couche caractères aide en décodage glouton ; elle aide moins une fois le KenLM ajouté, qui corrige déjà une partie de ces erreurs.

**Essais dérivés en échec.**

- w2v‑BERT SC‑CTC + syllabes entraîné depuis la base sur 50 000 pas (w2vsy) : système +0,0058 face à a3h. Prolongé de 12 000 pas à taux plus faible : +0,0020 (n.s.). Moyennes avec a3h : +0,0058 (50/50, significatif) et +0,0015 (70/30, n.s.).
- Même recette sur XLS‑R 1B : en retard sur les autres modèles au même pas, arrêté à 10 000 pas.
- Même recette sur omniASR_W2V_300M (variantes A, B, puis C avec deux nouvelles têtes CTC dédiées) : en retard sur nos modèles au même pas, non retenu comme vérificateur.

Pour ces deux derniers essais, seuls les verdicts sont archivés dans les fichiers de résultats, sans chiffres détaillés.

### 4.8 Finition sur les données vérifiées

Une reprise courte de a3h (4 000 pas, encodeur 5e‑6, tête 1,5e‑5) sur Train_reliable et Train_religious seulement a donné **w2vclean** : glouton −0,0017 (p = 0,059), KenLM −0,0004 (n.s.). Au classement public, w2vclean_xsel a gagné 0,0004 (0,069647 → 0,069236). Les moyennes a3h + w2vclean n'ont rien apporté.

### 4.9 Compression et frugalisation

La note « IA frugale » proposait de partir d'un grand modèle et de le compresser. Nous l'avons testée sous plusieurs formes.

| Expérience | Résultat | Verdict |
|---|---|---|
| SVD (factorisation de rang faible) du CTC 1B, 80 / 60 / 50 / 40 % du rang | glouton +0,013 / +0,057 / +0,146 / +0,594 ; avec KenLM s80 +0,0087 | échec |
| SVD de XLS‑R (par couche ou par matrice, 60 à 90 %) | glouton p90 +0,013, w90 +0,0055 ; comme vérificateur, +0,0003 à +0,0020 | échec |
| distil‑whisper large‑v3.5 | 919 Mo, RTF 2,47, 3,04 Go | hors limites |
| SenseVoice Small (234 M) affiné 50 000 pas | glouton 0,235 vs 0,132 pour a3h ; comme vérificateur +0,0018 à +0,0021 | échec |
| SenseVoice ajouté à a3h + XLS‑R | 1 188 Mo, RTF 1,006 | hors limites |
| omniASR_LLM_300M_v2 factorisé (6 couches, ρ 0,2, trames × 2, syllabes tonales) | frugal : 534 Mo, RTF 0,51, 1,93 Go ; score val_check 0,200 après 40 000 pas, contre 0,063 pour a3h | échec, arrêté |

**Lecture.** Sur nos modèles affinés, la SVD dégrade vite la qualité, même à 80 % du rang : les matrices utiles ne sont pas de rang faible. Les petits modèles conçus pour d'autres langues (SenseVoice) ou les grands modèles compressés après coup (LLM factorisé) restent loin d'un CTC de 600 M en INT8. La frugalité a été obtenue autrement : **quantification INT8 dynamique** et **calcul sélectif**, qui ne réécoute que les passages incertains.

### 4.10 FonW2V : poursuite du pré‑entraînement auto‑supervisé

**Audit (8 décembre).** Le checkpoint omniASR_W2V_300M contient tous les composants de l'objectif wav2vec 2.0 et se charge sans erreur. Mais il n'a pas d'état d'optimiseur, et son quantificateur est presque effondré sur le fongbe : perplexité de 6 à 9 sur 640 codes.

**Pré‑entraînement.** Environ 491 h d'audio, perte contrastive + diversité (0,1) + pénalité sur les caractéristiques (10), AdamW 2e‑5, 5 000 pas sur 2 GPU, audio brut non normalisé. La perplexité est montée d'environ 6 à 14 dès les 100 premiers pas, signe que le quantificateur réutilise plus de codes.

| Test | Modèle d'origine | FonW2V |
|---|---:|---:|
| Sonde linéaire des tons (couche 16) | 0,784 | **0,836** |
| Affinage CTC court de 3 000 pas, glouton | 0,304 | **0,253** |

**Affinage.** Avec la recette complète (SC‑CTC aux couches 8 et 16, tête de syllabes sans ton aux couches 4, 12 et 20, 43 000 pas puis finition), FonW2V (fwft4) reste moins bon que a3h : glouton 0,1416 contre 0,1316, KenLM 0,1303 contre 0,1232. L'avantage du pré‑entraînement, net au début, se réduit avec un affinage long.

**Comme vérificateur** à la place de XLS‑R : +0,0004 (n.s.). Pas de gain.

### 4.11 L'union des listes d'hypothèses : le meilleur système

**Observation décisive.** a3h et FonW2V se trompent sur des passages différents. La meilleure hypothèse possible est bien meilleure dans l'union de leurs listes que dans chaque liste séparée.

| Oracle (test interne) | @1 | @4 | @16 |
|---|---:|---:|---:|
| a3h seul | 0,1229 | 0,0966 | 0,0848 |
| FonW2V seul | 0,1299 | 0,1036 | 0,0902 |
| **Union des deux** | **0,1060** | **0,0828** | **0,0715** |

**Contrainte de frugalité.** Décoder tout l'audio avec les deux modèles donne un RTF de 1,07, hors limite. Solution : FonW2V ne décode que les tranches jugées incertaines par le modèle principal (environ 50 % de l'audio), après libération de la mémoire de w2v‑BERT.

**Choix dans l'union.** Pour chaque hypothèse h :

    score(h) = logP_CTC_w2v(h) + 0,5 × logP_CTC_FonW2V(h) + 0,75 × LM(h) + 1,0 × nb_mots(h)

logP_CTC est la probabilité CTC exacte (somme sur tous les alignements). Seuil d'incertitude 1,17, 16 hypothèses par modèle, faisceau 32. Tous les réglages ont été choisis sur les 1 000 clips de réglage.

| Système | Test interne | Δ | Score public |
|---|---:|---|---:|
| a3h + XLS‑R | 0,12145 | — | 0,069647 |
| Union a3h + FonW2V (INT8) | 0,11908 | −0,0024 [−0,0036 ; −0,0011] | 0,068860 |
| w2vclean + XLS‑R | 0,12126 | — | 0,069236 |
| **Union w2vclean + FonW2V** | **0,11872** | **−0,0025 [−0,0043 ; −0,0008]** | **0,068408** |

Frugalité mesurée par le script officiel : **965,3 Mo, RTF 0,903, 1,553 Go**. Conforme, mais avec une marge de vitesse faible : sur un processeur plus lent, le RTF pourrait dépasser 1.

### 4.12 Dernières pistes (11 décembre)

| Piste | Résultat | Verdict |
|---|---|---|
| XLS‑R comme second modèle de l'union | +0,0019 [+0,0003 ; +0,0036] | échec |
| Moyenne de poids FonW2V fwft2 + fwft4 | 30 % : +0,00003 (n.s.) ; 50 % : +0,0010 | échec |
| Union sur une plus grande part de l'audio | aucun gain exploitable dans le budget de vitesse | échec |

Aucune nouvelle soumission n'a été faite après union_wcl_fw4. Le système a été publié sur Hugging Face (§ 7).

---

## 5. Discussion

### 5.1 Ce qui a réellement fait baisser l'erreur

Le tableau suivant attribue la baisse du score public, de 0,0935 à 0,0684, aux changements successifs. Chaque ligne mesure le gain d'une étape par rapport à la précédente ; plusieurs étapes combinent plusieurs changements.

| Changement | Gain public | Part du gain total |
|---|---:|---:|
| KenLM FULL, tête syllabique, puis changement d'encodeur (OmniASR 300M → w2v‑BERT 2.0) | −0,0135 | 54 % |
| Vérification sélective par un second modèle (KD, puis XLS‑R) | −0,0020 | 8 % |
| Données JML et pseudo‑étiquettes (avec moyennes de poids) | −0,0029 | 12 % |
| InterCTC + Self‑Conditioned CTC, prolongements et syllabes | −0,0037 | 15 % |
| Moyenne de poids avec les incertaines réétiquetées (avg70) | −0,0017 | 7 % |
| Union avec FonW2V | −0,0008 | 3 % |
| Finition sur données vérifiées | −0,0004 | 2 % |

La somme des gains vaut −0,0250, soit l'écart total entre 0,0935 et 0,0684 (les pourcentages sont arrondis). Chaque gain est mesuré par rapport à la soumission précédente : l'ordre des étapes influence leur part respective.

### 5.2 Ce qui n'a pas marché, et pourquoi

1. **Apprendre au modèle à mieux choisir dans sa propre liste** (MWER, DPO, OTC, CR‑CTC, Joint CTC/Attention, sondes, reclasseurs). Le modèle « ne sait pas qu'il se trompe » : ses propres signaux ne séparent pas la bonne hypothèse des autres. L'entraîner sur ces signaux déplace le problème sans le résoudre.
2. **Mesurer la hauteur de la voix séparément** (encodeur tonal F0). Le ton fongbe dépend du contexte (abaissement, tons flottants) ; une F0 locale mal alignée ne suffit pas.
3. **Compresser de grands modèles** (SVD, LLM factorisé). Les poids affinés ne sont pas de rang faible ; et un décodeur autorégressif reste trop lent sur un cœur.
4. **Ajouter des textes produits par le modèle au KenLM.** Ces textes renforcent ses propres erreurs.
5. **Petits modèles conçus pour d'autres langues** (SenseVoice). Sans pré‑entraînement adapté, ils ne rattrapent pas l'écart.

### 5.3 Fiabilité de la validation interne

Le protocole réglage / test avec bootstrap a prédit correctement le sens de chaque changement soumis. L'amplitude a été bien prédite pour les premières soumissions (w2v_kdsel : −0,00135 attendu, −0,00127 obtenu ; avg70_kdsel : ≈ −0,0014 attendu, −0,0017 obtenu). Elle l'a été moins pour l'union a3h + FonW2V : −0,0024 attendu, −0,0008 obtenu. Une explication possible est que le test Zindi contient plus d'audio long ou d'autres locuteurs, où les deux modèles se ressemblent davantage.

### 5.4 Enseignements méthodologiques

1. Le choix de l'encodeur pèse plus que tout le reste.
2. Pour la sélection, il faut un **second regard acoustique indépendant**, pas un meilleur calcul sur le même regard.
3. Les données bruitées ou pseudo‑étiquetées servent mieux par moyenne de poids que par reprise seule.
4. Reprendre depuis un modèle moyenné l'éloigne de son point d'équilibre : il vaut mieux reprendre depuis un modèle entraîné, puis moyenner.
5. Les prolongements d'entraînement à taux plus faible paient souvent une fois, rarement deux (w2vsc2 oui, w2vsc3 non).
6. Fixer le critère de décision **avant** de regarder les résultats a évité plusieurs faux positifs.

---

## 6. Limites et menaces à la validité

- **Une seule graine** pour la plupart des entraînements. Les intervalles de confiance reflètent la variabilité des clips, pas celle de l'entraînement.
- **Validation réutilisée.** Les 2 590 clips de test interne ont servi à comparer de nombreux systèmes ; le choix final a donc un léger biais optimiste.
- **Domaine étroit.** Parole lue et lectures bibliques. Aucune mesure sur la parole spontanée, bruitée ou téléphonique.
- **Frugalité dépendante du matériel.** RTF de 0,903 sur notre processeur ; un processeur plus lent peut dépasser la limite.
- **Données externes.** Le corpus JML et les pseudo‑étiquettes ont été ajoutés après l'annonce de la levée de la restriction ; leurs conditions d'usage restent à vérifier pour toute redistribution.
- **Archives incomplètes.** Quelques essais (XLS‑R 1B, omniASR_W2V_300M avec têtes dédiées, troisième variante d'union) n'ont que leur verdict archivé.

---

## 7. Artefacts et reproductibilité

**Modèles publiés sur Hugging Face** (compte VynoDePal, dépôts privés au 13 décembre, collection « Fongbe ASR, modèles Fon ») :

| Dépôt | Contenu |
|---|---|
| VynoDePal/fongbe-tonal-asr-union | système complet de la meilleure soumission : w2v‑BERT INT8, FonW2V INT8, KenLM, code d'inférence, transcribe.py |
| VynoDePal/fongbe-w2v-bert-2.0-sc-ctc | transcripteur principal en FP32 (580,6 M de paramètres) |
| VynoDePal/fonw2v-300m | FonW2V pré‑entraîné (ssl/) et affiné CTC (ctc/) |

**Code.** Dépôt GitHub privé VynoDePal/fongbe-tonal-asr-research, organisé selon les sections de ce document. Une partie des scripts a été reconstituée après la suppression de l'instance de calcul ; la liste des scripts manquants est dans docs/MISSING.md.

**Résultats chiffrés.** Les comparaisons bootstrap, évaluations KenLM et mesures de frugalité citées ici proviennent des dossiers de diagnostic de l'instance de calcul, supprimée le 11 décembre ; leurs valeurs sont reprises dans ce document et dans l'annexe A.

**Environnement.** Python 3.11, torch 2.8.0, transformers 5.14.1, pyctcdecode 0.5.0, kenlm 0.2.0. Entraînement sur 2 × RTX 5060 Ti (Vast.ai) ; frugalité mesurée sur un cœur CPU avec le script officiel.

---

## 8. Conclusion

En trois semaines, nous sommes passés d'un premier modèle CTC affiné à un système de reconnaissance tonale du fongbe qui tient sur un seul cœur CPU. Ce système obtient 0,068408 au classement public Zindi, soit 27 % d'erreur en moins que notre première soumission avec modèle de langue, tout en respectant les trois limites de frugalité.

Le changement d'encodeur, l'apprentissage InterCTC + Self‑Conditioned CTC et un second modèle acoustique qui réécoute les passages incertains expliquent l'essentiel de ce gain. La limite principale reste la même du début à la fin : la bonne transcription est souvent parmi les hypothèses, mais le système ne sait pas la reconnaître, surtout pour les tons. Les pistes les plus prometteuses sont un second encodeur plus différent et mieux pré‑entraîné sur le fongbe, des données de parole spontanée pour élargir le domaine, et un budget de calcul qui permette l'union sur tout l'audio.

---

## Annexe A — Table de toutes les expériences

Δ : écart sur le composite du test interne face au système de référence de l'époque (négatif = meilleur). n.s. : non significatif.

| # | Expérience | Référence | Δ | Verdict |
|---:|---|---|---|---|
| 1 | B1, B1U (OmniASR 300M) | — | — | base |
| 2 | KenLM A_4 puis FULL_4 | B1U glouton | public 0,0935 → 0,0931 | réussi |
| 3 | Tête syllabique + n‑grammes (combo) | b1u_full | public −0,0070 | réussi |
| 4 | Professeur LLM + KD | B1U | KD glouton −0,009 | utile comme vérificateur |
| 5 | CTC 1B | — | meilleur vérificateur | trop gros |
| 6 | w2v‑BERT 2.0 | combo_full | public −0,0062 | **réussi** |
| 7 | Analyse du N‑best | — | oracle@16 ≈ 0,090 | diagnostic |
| 8 | MWER w2v‑BERT 2 000 pas | contrôle CTC | n.s. | échec |
| 9 | MWER OmniASR (diagnostic) | — | — | échec |
| 10 | OTC, CR‑CTC | contrôle | n.s. | échec |
| 11 | Whisper medium affiné | w2v‑BERT | 0,1553 | inférieur |
| 12 | Whisper comme évaluateur | production | −0,004 à −0,006 | non déployable |
| 13 | Mini‑décodeur 4 × 256 | production | −0,0005 n.s. | échec |
| 14 | Sondes de couches | — | 49 % | échec |
| 15 | Joint CTC/Attention | contrôle | dégradation | échec |
| 16 | Encodeur tonal F0 | — | 52,7 % | échec |
| 17 | Vérification KD sélective | w2v_full | −0,0013 | **réussi** |
| 18 | Incertaines textes d'origine (w2vu) | w2v‑BERT | +0,0019 n.s. | échec |
| 19 | Incertaines réétiquetées (w2vc12) | w2v‑BERT | −0,0010 n.s. | partiel |
| 20 | Moyenne avg70 | w2v‑BERT | −0,0029 | **réussi** |
| 21 | MWER incertaines depuis avg70 | avg70 | +0,0003 | échec |
| 22 | Reclasseur LightGBM | avg70 + KD | −0,0001 n.s. | échec |
| 23 | XLS‑R comme vérificateur | KD | −0,0009 | **réussi** |
| 24 | Tête transducteur hybride | CTC | +0,0036 | échec |
| 25 | Oracle tonal | — | 59 % de l'écart | diagnostic |
| 26 | DPO tonal | avg70 | +0,0008 | échec |
| 27 | JML transcrit (w2vjml) | système A | −0,0019 n.s. | soumis, public −0,0024 |
| 28 | XLS‑R + JML comme vérificateur | XLS‑R | +0,0004 | échec |
| 29 | Pseudo‑étiquettes 208 h (w2vpl) | w2vjml | −0,0015 n.s. | soumis |
| 30 | Moyennes a30 / a50 / a70 | w2vjml | n.s. | a30 soumis |
| 31 | SC‑CTC depuis la base (w2vsc) | a30 | −0,0016 n.s. | soumis, public −0,0004 |
| 32 | Prolongement w2vsc2 | w2vsc | −0,0032 | **réussi** |
| 33 | Prolongement w2vsc3 | w2vsc2 | +0,00003 | échec |
| 34 | Syllabes + caractères (sch) | w2vsc2 | glouton −0,0022 ; LM n.s. | partiel |
| 35 | Moyenne a3h | w2vsc2 | −0,0013 n.s. | soumis, public −0,0014 |
| 36 | distil‑whisper large‑v3.5 | — | RTF 2,47 | hors limites |
| 37 | Variantes KenLM LAJU, LAJUP | AJ_5 | +0,0015 / +0,0006 | échec |
| 38 | Pseudo‑étiquettes a3h + 12 000 pas | a3h | +0,0007 à +0,0012 | échec |
| 39 | SVD CTC 1B | CTC 1B | +0,013 à +0,59 | échec |
| 40 | SVD XLS‑R | XLS‑R | +0,0003 à +0,0020 | échec |
| 41 | XLS‑R 1B SC‑CTC + syllabes | — | en retard au même pas | échec |
| 42 | omniASR_W2V_300M SC‑CTC (A, B, C) | — | en retard au même pas | échec |
| 43 | w2v‑BERT SC‑CTC + syllabes 50 000 pas (w2vsy, w2vsy2) | a3h | +0,0020 à +0,0058 | échec |
| 44 | SenseVoice Small | a3h + XLS‑R | +0,0018 à +0,0021 | échec |
| 45 | LLM factorisé (SVD) | a3h | val_check 0,200 vs 0,063 | échec |
| 46 | Pénalité de blanc | a3h | +0,00007 | échec |
| 47 | MBR | a3h + XLS‑R | −0,0011 (p = 0,055) | échec |
| 48 | Finition sur données vérifiées (w2vclean) | a3h | public −0,0004 | réussi |
| 49 | Pré‑entraînement FonW2V (5 000 pas) | omniASR_W2V_300M | sonde +0,052 ; CTC court −0,051 | réussi |
| 50 | FonW2V affiné (fwft1 à fwft4) | a3h | +0,007 à +0,010 | inférieur seul |
| 51 | FonW2V comme vérificateur | XLS‑R | +0,0004 n.s. | échec |
| 52 | Union a3h + FonW2V | a3h + XLS‑R | −0,0024 | **réussi** |
| 53 | Union w2vclean + FonW2V | w2vclean + XLS‑R | −0,0025 | **réussi, meilleur système** |
| 54 | XLS‑R dans l'union | union_wcl | +0,0019 | échec |
| 55 | Moyenne fwft2 + fwft4 | fwft4 | +0,00003 / +0,0010 | échec |
| 56 | Union sur plus d'audio | union_wcl | aucun gain dans le budget | échec |
