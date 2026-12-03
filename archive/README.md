# Archive

Éléments conservés pour l'historique du projet, mais qui ne font plus partie du pipeline actuel.

- `rapport_TX_HOI_2025.pdf` : rapport final de la TX (juin 2025, version compressée).
  Les chiffres qu'il contient correspondent au modèle entraîné à l'époque, dont les poids
  n'ont pas été conservés ; le README racine donne les résultats du pipeline actuel.
- `entrainement_2025/` : pipeline d'entraînement et d'analyse de bout en bout utilisé pendant la TX.
- `resultats_2025/` : figures et métriques du modèle du rapport.
- `perception_detectron2/` : première phase du projet (segmentation panoptique Detectron2, nœud ROS 2).
- `annotation_intermediaire/` : sauvegardes de l'annotation avant fusion
  (`dataset_save_bicycle_421_sample.json` : 412 images, `dataset_save_skate_621_sample.json` : 621 images).
  Le dataset fusionné utilisé pour l'entraînement est `data/dataset.json` (1033 images).
