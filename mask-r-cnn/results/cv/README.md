# Comparaison des variantes en validation croisée

Validation croisée en 5 blocs sur les 1033 images, répétée 3 fois avec des découpages différents (les mêmes pour toutes les variantes). Moyenne ± écart-type entre répétitions, en %. Δ F1 TP : écart apparié à la baseline (moyenne ± écart-type des écarts par répétition, en points). Gagnées / perdues : images que la variante classe bien (TP) et la baseline mal, et l'inverse, cumulées sur les répétitions. Généré par `cv_eval.py --compare`.

| Variante | Paramètres | Acc. TP | F1 TP | TP vélo | TP skate | Acc. BP | F1 BP | Δ F1 TP | Gagnées / perdues |
|---|---|---|---|---|---|---|---|---|---|
| baseline | — | 70.5 ± 2.0 | 71.7 ± 1.9 | 58.0 ± 2.7 | 78.7 ± 1.5 | 79.3 ± 2.8 | 78.0 ± 2.8 | — | — |
| masques | use_masks=True | 73.4 ± 3.4 | 74.3 ± 3.3 | 62.7 ± 6.0 | 80.6 ± 1.7 | 80.1 ± 2.7 | 78.9 ± 3.0 | +2.6 ± 2.6 | 300 / 208 |
| pose | use_pose=True | 73.6 ± 1.2 | 74.1 ± 1.0 | 63.8 ± 1.3 | 80.1 ± 1.6 | 80.3 ± 0.5 | 79.0 ± 0.7 | +2.4 ± 2.9 | 306 / 210 |
| dropout_03 | dropout=0.3 | 71.4 ± 1.4 | 73.1 ± 0.9 | 60.1 ± 1.3 | 79.0 ± 1.5 | 79.8 ± 1.7 | 78.9 ± 1.4 | +1.4 ± 1.0 | 262 / 232 |
