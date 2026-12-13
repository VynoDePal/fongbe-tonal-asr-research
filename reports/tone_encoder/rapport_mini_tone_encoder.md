# Mini Tone Encoder indépendant — phases 1 à 3

29/11/2026. Aucun entraînement de W2V-BERT, aucun checkpoint ni aucune soumission modifiés, données de la compétition uniquement.
Ensemble de confirmation (714 + 351 clips) jamais lu. Critère : score Zindi général + 0,5 × religieux.

## Décision : NO-GO pour le CNN / BiGRU tonal

Les caractéristiques acoustiques directes (F0, prosodie, mel, durée, énergie, contexte) contiennent une vraie information tonale,
mais elle ne départage pas les cas où CTC + KenLM se trompe : au mieux 52,7 % de bons choix (hasard = 50 %).
Aucun reclassement n'est significatif face à la production. Le coût CPU serait négligeable (RTF + 0,007 à 0,008).

## Phase 1 — Signal acoustique

- F0 Praat (to_pitch_ac, 60–500 Hz) et F0 par autocorrélation normalisée (fenêtre de Hann 40 ms, pénalité d'octave), pas de 10 ms.
- Auto-test : F0 exacte sur signaux synthétiques à 110, 180 et 260 Hz ; pente montante détectée sur un glissando ; aucun voisement sur du bruit faible.
- Validation (2 503 clips) : voisement Praat 42 %, autocorrélation 70 % ; sur les trames voisées pour les deux, 95 % d'accord à un demi-ton, 2,8 % d'erreurs d'octave.
- Normalisation : demi-tons relatifs à la médiane du clip ; trames non voisées exclues ; sauts isolés > 4 demi-tons corrigés.
- Segments : alignement forcé existant ; décalage et marge choisis sur le réglage : +60 ms (bord de la grille testée, gain marginal au-delà de +30 ms), marge 20 ms.
- Par syllabe (271 variables) : contour F0 (5 points, niveau, pente, étendue, pic), hauteur relative aux syllabes voisines, durée, énergie, 40 mel en 3 parties, contexte mel et F0 des voisines.

## Phase 2 — Classifieurs (8 000 clips de Train_reliable, 202 876 syllabes ; aucun locuteur ni transcription de validation)

| Configuration | Précision test | Macro-F1 | Tons minoritaires |
|---|---|---|---|
| A — a priori textuel par syllabe | 78,5 % | 53,3 | 33,0 % |
| B — F0 + prosodie, Praat (LightGBM) | 71,2 % | 47,1 | 55,0 % |
| B — F0 + prosodie, autocorrélation (LightGBM) | 69,7 % | 44,8 | 52,2 % |
| C — mel seul (LightGBM) | 61,0 % | 32,3 | 43,1 % |
| D — tout (LightGBM) | 74,9 % | 57,3 | 54,2 % |
| D — tout (régression logistique) | 66,8 % | 41,6 | 50,7 % |
| Repère : sonde couche 24 de W2V-BERT | 94,8 % | 91,7 | 66,7 % |

Importance (LightGBM D) : mel 29 %, F0 Praat 23 %, contexte mel 15 %, contexte F0 12 %, durée 5 %, F0 autocorrélation 5 %.

## Phase 3 — Complémentarité (test, 1 249 clips ; 914 erreurs de ton du top 1, 8 437 paires top 1 / variante)

| Modèle | Erreur de ton du top 1 : préfère la référence | dont ton minoritaire | Fausses alertes si top 1 juste | Bon choix quand le contrôle se trompe | quand il a raison |
|---|---|---|---|---|---|
| A — a priori | 38,1 % | 30,9 % | 19,8 % | 39,4 % | 58,8 % |
| B Praat (GBM) | 44,5 % | 42,9 % | 27,5 % | 51,1 % | 57,8 % |
| D tout (GBM) | 41,8 % | 38,0 % | 23,2 % | 49,8 % | 61,2 % |
| D tout (LR) | 46,8 % | 44,5 % | 32,2 % | 52,7 % | 55,1 % |

Discrimination (ROC-AUC / PR-AUC de la meilleure hypothèse) : CTC 0,663 / 0,291 ; KenLM 0,620 / 0,254 ; fusion de production 0,687 / 0,321 ;
GBM D seul 0,582 / 0,205 ; contrôle re-réglé 0,689 / 0,325 ; contrôle + GBM D 0,690 / 0,328.

Reclassement du N-best de production (production 0,1232 ; contrôle re-réglé 0,1235) :

| Score ajouté | Critère | Δ vs production [IC 95 % clips] | [IC 95 % grappes locuteur/chapitre] |
|---|---|---|---|
| A — a priori | 0,1234 | +0,0002 [−0,0010 ; +0,0015] | [−0,0015 ; +0,0016] |
| B Praat (GBM) | 0,1231 | −0,0001 [−0,0012 ; +0,0010] | [−0,0012 ; +0,0010] |
| B autocorr. (GBM), retenu sur le réglage | 0,1234 | +0,0002 [−0,0009 ; +0,0013] | [−0,0008 ; +0,0011] |
| D tout (GBM) | 0,1233 | +0,0001 [−0,0010 ; +0,0011] | [−0,0007 ; +0,0009] |
| D tout (LR) | 0,1232 | −0,0001 [−0,0011 ; +0,0011] | [−0,0010 ; +0,0008] |

Régression logistique sur les paires : seul GBM D réduit significativement la perte au-delà de CTC + KenLM + a priori
(−0,0010 [−0,0016 ; −0,0004], AUC 0,707 contre 0,705) — information réelle mais trop faible pour changer les choix.

RTF ajouté mesuré sur un thread (200 clips, 23 min d'audio) : D + LR 0,0071 ; D + LightGBM 0,0081 ; B Praat + LR 0,0053
(F0 Praat 0,0041, F0 autocorrélation 0,0018). Marge disponible 0,287.

## Lecture

- Sur les tons minoritaires, l'acoustique directe fait mieux que l'a priori textuel (54–55 % contre 33 %) : le signal existe.
- Mais sur les syllabes où W2V-BERT + KenLM se trompe, ce signal n'a raison qu'une fois sur deux : les erreurs restantes sont
  des cas acoustiquement ambigus ou mal annotés, pas des cas où une écoute indépendante simple tranche.
- Le gain de Whisper (−0,0047) venait de l'interaction acoustique + contexte dans un grand modèle ; ni les sondes, ni le
  Mini-AED, ni le joint, ni l'encodeur tonal ne le reproduisent.
- Limites : classifieurs simples ; décalage optimal au bord de la grille ; un CNN pourrait gagner quelques points de précision,
  mais il faudrait passer de 50 % à nettement plus sur les paires disputées, ce qui paraît peu probable.

## Fichiers

- analyse.json, analyse.csv.
- Scripts : code/tone_lib.py, tone_frames.py, tone_classify.py, tone_rtf.py, probe_analyze.py (bootstrap par grappes, AUC), run_tone.sh.
- Sur l'instance : /workspace/zindi/diag_tone/ (pistes acoustiques, classifieurs et modèles).
