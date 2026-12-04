# Dataset v2 : comparaison des variantes en validation croisée

Validation croisée en 5 blocs sur les 988 images annotées de la v2 (3 répétition(s), mêmes découpages pour toutes les variantes), en %. Évaluation par relation : voir `train_v2.py`. Δ F1 : écart apparié à la baseline, en points. Généré par `train_v2.py --compare`.

| Variante | Paramètres | F1 relations | F1 vélo | F1 skate | Rappel | Précision | Acc. relations détectées | F1 passif | Δ F1 |
|---|---|---|---|---|---|---|---|---|---|
| baseline | — | 62.2 ± 0.9 | 58.8 ± 1.1 | 63.2 ± 1.6 | 73.5 ± 1.1 | 71.9 ± 0.5 | 77.7 ± 1.2 | 45.1 ± 1.3 | — |
| masques_pose | use_masks=True, use_pose=True | 68.8 ± 1.1 | 65.8 ± 1.3 | 68.7 ± 1.2 | 77.3 ± 0.8 | 78.4 ± 1.3 | 81.8 ± 0.9 | 53.5 ± 2.4 | +6.6 |
