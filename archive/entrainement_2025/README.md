# Entraînement et analyse de 2025 (bout en bout)

Pipeline utilisé pendant la TX : `hoi_trainer.py` refait le forward complet de Mask R-CNN
à chaque epoch (environ 107 s/epoch sur GPU, ~3 h pour 100 epochs), `analyse.ipynb` calcule
les matrices de confusion (avec `fonction_analyse.py`) à partir d'un checkpoint (`model_v3.pth`, non conservé).

Remplacé par `mask-r-cnn/cache_features.py` + `mask-r-cnn/train_head.py` : Mask R-CNN étant gelé,
ses features sont calculées une seule fois, et l'entraînement de la tête HOI prend quelques secondes
par epoch, sur CPU comme sur GPU.

Ces fichiers sont conservés tels quels (ils importent les modules de `mask-r-cnn/` et ne se lancent
pas depuis ce dossier).
