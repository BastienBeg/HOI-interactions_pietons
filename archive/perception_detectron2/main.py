import cv2
import torch
from detectron2 import model_zoo
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog
import matplotlib.pyplot as plt

from utils import *
# Configuration
cfg = get_cfg()

# cfg.merge_from_file(model_zoo.get_config_file("COCO-PanopticSegmentation/panoptic_fpn_R_101_3x.yaml"))
# cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-PanopticSegmentation/panoptic_fpn_R_101_3x.yaml")

cfg.merge_from_file(model_zoo.get_config_file("COCO-PanopticSegmentation/panoptic_fpn_R_50_1x.yaml"))
cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-PanopticSegmentation/panoptic_fpn_R_50_1x.yaml")
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5  # Seuil de confiance
cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Créer le prédicteur
predictor = DefaultPredictor(cfg)


def main():
    # Charger une image
    image = cv2.imread("abbey-road.jpg")


    # Faire l'inférence
    outputs = predictor(image)
  
    # Récupérer les métadonnées
    metadata = MetadataCatalog.get(cfg.DATASETS.TRAIN[0])

    # Extraire les informations sur les personnes
    panoptic_seg = outputs["panoptic_seg"][0]
    segments_info = outputs["panoptic_seg"][1]
    humans = extraire_instances_humaines(image, panoptic_seg, segments_info, metadata)
    # Visualiser les résultats
    # vis_image = visualiser_instances_humaines(image, humans)
    # plt.imshow(vis_image)

    # Afficher un résumé des informations
    resume = generer_resume_humains(humans)
    print(resume)

if __name__ == "__main__" :
    main()