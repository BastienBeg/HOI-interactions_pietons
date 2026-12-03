# Comparaison des variantes

Moyenne ± écart-type sur 5 graines (split et initialisation différents), jeu de test, en %. Δ F1 TP : écart à la baseline en points. Généré par `compare_experiences.py`.

| Variante | Paramètres | Acc. TP | F1 TP | TP vélo | TP skate | Acc. BP | F1 BP | Δ F1 TP |
|---|---|---|---|---|---|---|---|---|
| baseline | — | 72.9 ± 2.5 | 73.7 ± 3.3 | 61.9 ± 1.8 | 80.2 ± 3.7 | 79.7 ± 4.2 | 78.1 ± 4.4 | +0.0 |
| dropout_03 | dropout=0.3 | 73.1 ± 5.7 | 75.1 ± 5.2 | 63.2 ± 9.8 | 79.6 ± 4.8 | 80.4 ± 4.9 | 79.6 ± 4.5 | +1.3 |
| wd_01 | weight_decay=0.1 | 73.5 ± 4.2 | 74.2 ± 3.3 | 63.2 ± 5.3 | 80.2 ± 4.0 | 80.8 ± 5.1 | 79.7 ± 4.4 | +0.5 |
| label_smoothing_01 | label_smoothing=0.1 | 71.8 ± 2.7 | 74.0 ± 3.1 | 62.9 ± 6.5 | 77.7 ± 2.0 | 81.0 ± 3.6 | 79.2 ± 4.7 | +0.3 |
| dropout_05 | dropout=0.5 | 72.2 ± 3.6 | 73.6 ± 6.2 | 60.0 ± 8.0 | 80.2 ± 4.0 | 80.5 ± 3.3 | 79.3 ± 4.8 | -0.1 |
| wd_001 | weight_decay=0.01 | 71.0 ± 1.8 | 72.3 ± 0.4 | 60.0 ± 4.3 | 78.3 ± 3.6 | 79.7 ± 2.8 | 78.6 ± 2.3 | -1.4 |
| flip_05 | flip_prob=0.5 | 70.9 ± 3.8 | 71.8 ± 3.7 | 59.0 ± 6.6 | 78.7 ± 2.1 | 80.5 ± 4.3 | 78.6 ± 3.9 | -1.9 |
| jitter_005 | box_jitter=0.05 | 70.9 ± 1.7 | 71.7 ± 2.8 | 59.7 ± 1.6 | 78.3 ± 2.4 | 77.7 ± 1.7 | 76.2 ± 2.4 | -2.0 |
| poids_using1_passif1 | class_weights=[0.1, 1.0, 1.0] | 71.7 ± 2.1 | 71.0 ± 1.6 | 57.1 ± 4.6 | 81.3 ± 2.2 | 80.0 ± 1.5 | 76.5 ± 2.1 | -2.7 |
| poids_nc02_using1_passif2 | class_weights=[0.2, 1.0, 2.0] | 69.0 ± 2.1 | 69.8 ± 5.1 | 59.7 ± 5.7 | 75.1 ± 4.7 | 77.1 ± 2.6 | 75.3 ± 5.0 | -3.9 |
| poids_using05_passif1 | class_weights=[0.1, 0.5, 1.0] | 69.0 ± 2.1 | 69.8 ± 5.1 | 59.7 ± 5.7 | 75.1 ± 4.7 | 77.1 ± 2.6 | 75.3 ± 5.0 | -3.9 |
