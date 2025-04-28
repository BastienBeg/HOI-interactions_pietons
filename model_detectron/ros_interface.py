import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np
import torch
from detectron2 import model_zoo
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog
import matplotlib.pyplot as plt
from utils import extraire_instances_humaines, extraire_info_liste_label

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



class SegmentationNode(Node):
    def __init__(self):
        super().__init__('segmentation_node')
        self.bridge = CvBridge()

        # On subscribe au topic lié à la caméra de la voiture
        self.subscription = self.create_subscription(
            Image,
            'topic_de_limage',
            self.image_callback,
            10)

        # Publication des données pour les labels humains
        self.human_publisher = self.create_publisher(
            TypeCustom, # Il faudra définir le type custom pour supporter une liste de dictionnaire que l'on renvoie
            '/outputs/human_labels',
            10) # Buffer à redéfir plus tard selon les essais effectué

        # Publication des données pour les labels larges
        self.general_publisher = self.create_publisher(
            TypeCustom, # Pareil que ci-dessus
            '/outputs/general_labels',
            10) 

        self.get_logger().info("Segmentation node started.")

    def image_callback(self, msg):
        try:
            # Conversion ROS 2 Image -> OpenCV image
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

            # Prédictions fais avec detectron2, outputs de type dict avec la segmentation d'instance, sémantique et panoptique
            outputs = predictor(cv_image)

            # Extraction des données à renvoyer (liste de dictionnaire avec les instances et les masques associés)
            human_output = self.extract_human_info(outputs, cv_image) # uniquement les personnes
            general_output = self.extract_general_labels(outputs) # les classes (vélo, moto, voiture, personne, feux de route, route)

            # Adaptation des sorties en type custom pour publication
            # --- A définir ---
            human_custom_type = None
            general_custom_type = None


            # Publication des masques
            self.human_publisher.publish(human_custom_type)
            self.general_publisher.publish(general_custom_type)

            self.get_logger().info("Output de la perception publié (humains et généraux).")
        except Exception as e:
            self.get_logger().error(f"Erreur dans le callback d'image : {e}")

    def extract_human_info(self, outputs, image):
        """
        Extraire les output voulu pour la localisation pour les labels humains à partir des sorties du modèle.
        """
        # la fonction retourne une liste composé de dictionnaires de la forme suivante : 

        # person_info = {
        #     "id": segment_id,
        #     "mask": person_mask,
        #     "bbox": bbox,
        #     "confidence": segment.get("score", 0),
        #     "area": person_mask.sum(),
        #     "on_road": on_road,
        #     "on_bicycle": on_bicycle,
        #     "on_motorcycle": on_motorcycle
        # }
        metadata = MetadataCatalog.get(cfg.DATASETS.TRAIN[0])
        return extraire_instances_humaines(image, outputs["panoptic_seg"],  outputs["panoptic_seg"][1], metadata)


    def extract_general_labels(self, outputs, image):
        """
        Extraire les masques pour les labels généraux à partir des sorties du modèle.
        """
        # la fonction retourne une liste de dictionnaire de la forme suivante :
        # instance_info = {
        #         "id": segment_id,
        #         "mask": instance_mask,
        #         "bbox": bbox,
        #         "confidence": segment.get("score", 0),
        #         "cat_name" : cat_names_id[segment_id],
        #     }

        # Exemple : Inclure toutes les classes
        metadata = MetadataCatalog.get(cfg.DATASETS.TRAIN[0])
        return extraire_info_liste_label(image, outputs, metadata, ["person", "bicycle", "motorcycle", "car", "traffic light", "road"])


def main(args=None):
    rclpy.init(args=args)
    node = SegmentationNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
