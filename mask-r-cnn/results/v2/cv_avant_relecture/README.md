# Dataset v2 : comparaison des variantes en validation croisée

Validation croisée en 5 blocs sur les 1009 images annotées de la v2 (3 répétition(s), mêmes découpages pour toutes les variantes), en %. Évaluation par relation : voir `train_v2.py`. Δ F1 : écart apparié à la baseline, en points. Généré par `train_v2.py --compare`.

| Variante | Paramètres | F1 relations | F1 vélo | F1 skate | Rappel | Précision | Acc. relations détectées | F1 passif | Δ F1 |
|---|---|---|---|---|---|---|---|---|---|
| baseline | — | 58.8 ± 1.9 | 56.3 ± 0.0 | 58.1 ± 4.4 | 72.6 ± 0.7 | 65.0 ± 2.1 | 79.4 ± 0.7 | 42.4 ± 3.8 | — |
| masques_pose | use_masks=True, use_pose=True | 66.0 ± 0.6 | 64.7 ± 0.0 | 64.5 ± 1.5 | 76.4 ± 1.4 | 72.7 ± 2.5 | 83.6 ± 1.5 | 51.7 ± 0.9 | +7.2 |
| masques | use_masks=True | 64.7 ± 2.0 | 63.6 ± 2.3 | 62.9 ± 2.2 | 75.8 ± 1.1 | 72.0 ± 2.3 | 82.9 ± 1.2 | 49.5 ± 3.7 | +5.9 |
| pose | use_pose=True | 64.0 ± 0.9 | 63.3 ± 0.2 | 62.1 ± 2.7 | 74.9 ± 0.6 | 73.0 ± 1.5 | 81.9 ± 0.7 | 47.7 ± 1.5 | +5.3 |
