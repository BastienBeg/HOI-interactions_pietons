# Résultats de 2025

Figures et métriques du modèle présenté dans le rapport (`../rapport_TX_HOI_2025.pdf`) :
matrices de confusion « stricte » (TP) et « bonne paire » (BP), exemples d'erreurs,
courbes d'entraînement.

Ce modèle a été entraîné avec une version du code qui contenait un bug : avec un batch de
plus d'une image, les features RoI des images 2 à 4 étaient extraites sur la carte de features
de la première image. Les résultats actuels (code corrigé, nouveau protocole d'évaluation)
sont dans `mask-r-cnn/results/`.

Les exemples d'inférence du rapport (images trouvées en ligne, licence non vérifiée) n'ont pas été conservés ici.
