# Code de 2025 (entraînement et analyse de bout en bout)

Version du code utilisée pendant la TX, conservée telle quelle : c'est elle qui a produit les résultats
du rapport (`../rapport_TX_HOI_2025.pdf`) et les figures de `../resultats_2025/`.

- `mask_rcnn.py`, `hoi_head.py`, `custom_dl.py` : modèle, tête HOI et dataset dans leur version de 2025.
  `mask_rcnn.py` contient le bug corrigé depuis : avec un batch de plusieurs images, les features RoI
  étaient toutes extraites sur la carte de features de la première image (et dans le mauvais repère d'échelle).
- `hoi_trainer.py`, `train.ipynb`, `training_config.json` : entraînement de bout en bout, qui refait le forward
  complet de Mask R-CNN à chaque epoch (environ 107 s par epoch sur GPU, ~3 h pour 100 epochs).
- `fonction_analyse.py`, `analyse.ipynb` : matrices de confusion et affichage des erreurs, à partir d'un checkpoint
  (`model_v3.pth`) qui n'a pas été conservé.

Le dossier est autonome (les imports pointent vers les fichiers de ce dossier), mais les chemins de données
sont ceux de l'ancienne organisation (`../data`, `../checkpoints`) et `seaborn` / `pytorch-ignite` ne font plus
partie de `requirements.txt`.

Remplacé par `mask-r-cnn/` : extraction des features corrigée, cache des sorties de Mask R-CNN
(`cache_features.py`), entraînement et évaluation de la tête HOI sur ce cache (`train_head.py`).
