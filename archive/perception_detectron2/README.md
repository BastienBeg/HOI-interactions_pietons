# Archive — perception panoptique avec Detectron2

Première phase de la TX (début de semestre), menée pour l'association Utonome
(véhicule autonome) avant le recentrage sur la détection d'interactions humain-objet.

Contenu :

- `main.py`, `main.ipynb`, `utils.py` : segmentation panoptique avec le modèle
  `panoptic_fpn_R_50_1x` de Detectron2 (pré-entraîné COCO), extraction des instances
  humaines, statistiques et export JSON.
- `ros_interface.py` : nœud ROS 2 qui applique le modèle aux images d'un topic caméra.
- `analyse_model/` : visualisation de l'architecture (backbone, RPN, têtes RoI, segmentation sémantique).
- `Perception_demo.pdf` : présentation de cette phase.

Ce code n'est plus maintenu et n'est pas couvert par l'environnement Docker du repo
(Detectron2 et ROS 2 sont à installer à part). Le projet final se trouve dans `mask-r-cnn/`.
