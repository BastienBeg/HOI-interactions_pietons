# Baselines et référence externe (UPT)

Généré par `python mask-r-cnn/baseline_upt.py compare`. Mêmes images (988), même appariement, mêmes
seuils de taille et même suppression des doublons pour toutes les lignes. En %, moyenne ± écart-type entre
répétitions pour les modèles entraînés (validation croisée), valeur unique pour les lignes sans
entraînement. Les seuils réglés le sont sur les prédictions d'évaluation elles-mêmes (favorable aux deux).

| | F1 relations | vélo | skateboard | F1 using | F1 passif | précision | rappel | exactitude détectées | détection |
|---|---|---|---|---|---|---|---|---|---|
| Toutes les paires détectées en *using* (sans apprentissage) | 20.0 | 14.3 | 25.7 | 40.1 | 0.0 | 25.5 | 75.0 | 79.3 | 94.5 |
| *Using* si les boîtes se recouvrent (sans apprentissage) | 36.4 | 29.9 | 41.5 | 72.8 | 0.0 | 59.9 | 74.1 | 78.4 | 94.5 |
| Tête sur la géométrie des boîtes seule (validation croisée) | 53.4 ± 2.0 | 46.5 ± 2.1 | 56.9 ± 2.1 | 74.7 ± 1.3 | 32.0 ± 2.8 | 59.9 ± 1.4 | 72.0 ± 0.7 | 76.2 ± 0.7 | 94.5 ± 0.0 |
| Tête de base : image + géométrie (validation croisée) | 62.2 ± 0.9 | 58.8 ± 1.1 | 63.2 ± 1.6 | 79.3 ± 0.7 | 45.1 ± 1.3 | 71.9 ± 0.5 | 73.5 ± 1.1 | 77.7 ± 1.2 | 94.5 ± 0.0 |
| **Notre tête + masques + pose (validation croisée)** | 68.8 ± 1.1 | 65.8 ± 1.3 | 68.7 ± 1.2 | 84.0 ± 0.5 | 53.5 ± 2.4 | 78.4 ± 1.3 | 77.3 ± 0.8 | 81.8 ± 0.9 | 94.5 ± 0.0 |
| Notre tête + masques + pose, seuil réglé (0,4) | 68.9 ± 1.0 | 66.0 ± 1.0 | 69.0 ± 1.6 | 84.0 ± 0.5 | 53.9 ± 2.3 | 77.8 ± 1.2 | 77.9 ± 0.6 | 82.4 ± 0.6 | 94.5 ± 0.0 |
| UPT, référence externe, seuil par défaut (0,2) | 67.4 | 57.7 | 75.7 | 81.8 | 53.0 | 82.2 | 71.2 | 76.9 | 92.6 |
| UPT, référence externe, meilleur seuil (0,05) | 71.2 | 64.2 | 76.3 | 81.9 | 60.5 | 79.7 | 75.6 | 81.7 | 92.6 |

## Sensibilité à la table de correspondance

| Variante de la table verbes → classes | F1 à 0,2 | F1 au meilleur seuil | meilleur seuil |
|---|---|---|---|
| principale (`configs/upt_verbes.json`) | 67.4 | 71.2 | 0.05 |
| using strict : ride, sit_on, straddle, stand_on | 67.4 | 71.3 | 0.05 |
| passif restreint : carry, hold, push, walk, pick_up | 66.7 | 71.1 | 0.05 |

## Balayage du seuil (table principale)

| seuil sur le score d'UPT | F1 relations | précision | rappel |
|---|---|---|---|
| 0.02 | 71.0 | 76.7 | 77.1 |
| 0.05 | 71.2 | 79.7 | 75.6 |
| 0.1 | 70.5 | 81.3 | 74.3 |
| 0.15 | 68.8 | 82.0 | 72.3 |
| 0.2 | 67.4 | 82.2 | 71.2 |
| 0.3 | 66.1 | 83.8 | 69.1 |
| 0.4 | 64.8 | 84.9 | 66.5 |
| 0.5 | 63.0 | 86.8 | 63.3 |
| 0.6 | 58.1 | 88.6 | 57.6 |
| 0.7 | 51.1 | 92.2 | 48.1 |
