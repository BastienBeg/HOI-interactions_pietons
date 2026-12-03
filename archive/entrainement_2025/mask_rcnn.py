import torch
import torch.nn as nn
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.roi_heads import RoIHeads
from torchvision.ops import MultiScaleRoIAlign
from typing import Dict, List, Tuple, Optional
import hoi_head
from torchvision.ops import box_iou


class MaskRCNNWithHOI(nn.Module):
    """
    Mask R-CNN modifié pour extraire les features RoI nécessaires pour la détection HOI.
    Classes d'intérêt: person (1), bicycle (2), skateboard (41)
    """
    
    def __init__(self, pretrained=True, num_classes=91):
        super().__init__()
        
        # Charger le modèle Mask R-CNN pré-entraîné
        self.maskrcnn = maskrcnn_resnet50_fpn(pretrained=pretrained, num_classes=num_classes)
        
        self.hoi_head = hoi_head.HOIHead()

        # On gèle tous les poids de Mask R-CNN
        for param in self.maskrcnn.parameters():
            param.requires_grad = False

        # Classes d'intérêt pour HOI
        self.hoi_classes = {1: 'person', 2: 'bicycle', 41: 'skateboard'}
        
        # Créer un MultiScaleRoIAlign identique à celui de Mask R-CNN
        # pour recalculer les features sur nos boxes d'intérêt
        self.roi_align = MultiScaleRoIAlign(
            featmap_names=['0', '1', '2', '3'],  # Niveaux de la FPN
            output_size=7,
            sampling_ratio=2
        )
        
    def forward(self, images: List[torch.Tensor], targets: Optional[List[Dict[str, torch.Tensor]]] = None):
        """
        Forward pass qui retourne les détections standard + les features HOI
        
        Returns:
            - detections: résultats standard de Mask R-CNN avec 'hoi_logits' et 'pair_boxe' ajouté
        """
        # Préparation des images (comme dans Mask R-CNN standard)
        original_image_sizes = []
        for img in images:
            val = img.shape[-2:]
            original_image_sizes.append((val[0], val[1]))
        batch_size = len(images)

        # Transform des images
        images, targets = self.maskrcnn.transform(images, targets)
        
        # Extraction des features du backbone
        features = self.maskrcnn.backbone(images.tensors)
        
        # Génération des propositions RPN
        proposals, proposal_losses = self.maskrcnn.rpn(images, features, targets)
        
        # Détections finales via RoI Head
        detections, detector_losses = self.maskrcnn.roi_heads(features, proposals, images.image_sizes, targets)
        
        # Post-processing standard
        detections = self.maskrcnn.transform.postprocess(detections, images.image_sizes, original_image_sizes)
        
        # Extraction des features HOI
        hoi_features = self._extract_hoi_features(features, detections, original_image_sizes)
        
        detections = self._add_hoi_outputs(detections, hoi_features)
        

        return detections
    
    def _extract_hoi_features(self, features: Dict[str, torch.Tensor], 
                            detections: List[Dict[str, torch.Tensor]], 
                            image_sizes: List[Tuple[int, int]]) -> Dict[str, torch.Tensor]:
        """
        Extrait les features RoI pour les classes d'intérêt (person, bicycle, skateboard)
        
        Returns:
            Dict contenant:
            - 'person_features': [N_persons, 256, 7, 7]
            - 'object_features': [N_objects, 256, 7, 7] (bicycle + skateboard)
            - 'person_boxes': [N_persons, 4]
            - 'object_boxes': [N_objects, 4]
            - 'object_labels': [N_objects] (2 pour bicycle, 41 pour skateboard)
            - 'batch_indices': indices des images pour chaque détection
        """
        
        all_person_boxes = []
        all_object_boxes = []
        all_object_labels = []
        all_batch_indices_person = []
        all_batch_indices_object = []
        
        # Parcourir toutes les images du batch
        for batch_idx, detection in enumerate(detections):
            boxes = detection['boxes']
            labels = detection['labels']
            scores = detection['scores']
            
            # Filtrer par score de confiance (optionnel)
            valid_indices = scores > 0.5
            boxes = boxes[valid_indices]
            labels = labels[valid_indices]
            
            # Séparer les persons et les objets d'intérêt
            person_mask = labels == 1  # person
            object_mask = (labels == 2) | (labels == 41)  # bicycle ou skateboard
            
            if person_mask.sum() > 0:
                person_boxes = boxes[person_mask]
                # Normaliser les boxes par rapport à la taille de l'image
                # print(h, w)
                h, w = image_sizes[batch_idx]
                person_boxes = person_boxes / torch.tensor([w, h, w, h], device=boxes.device)
                
                all_person_boxes.append(person_boxes)
                all_batch_indices_person.extend([batch_idx] * len(person_boxes))
            
            if object_mask.sum() > 0:
                object_boxes = boxes[object_mask]
                object_labels = labels[object_mask]
                # Normaliser les boxes
                h, w = image_sizes[batch_idx]
                object_boxes = object_boxes / torch.tensor([w, h, w, h], device=boxes.device)
                
                all_object_boxes.append(object_boxes)
                all_object_labels.append(object_labels)
                all_batch_indices_object.extend([batch_idx] * len(object_boxes))
        
        # Concaténer toutes les boxes
        if all_person_boxes:
            if len(all_person_boxes) == 1:
                all_person_boxes = all_person_boxes[0]
            else:
                all_person_boxes = torch.cat(all_person_boxes, dim=0)
            all_batch_indices_person = torch.tensor(all_batch_indices_person, device=all_person_boxes.device)
        else:
            all_person_boxes = torch.empty((0, 4), device=next(iter(features.values())).device)
            all_batch_indices_person = torch.empty((0,), device=next(iter(features.values())).device, dtype=torch.long)
        
        if all_object_boxes:
            if len(all_object_boxes) == 1:
                all_object_boxes = all_object_boxes[0]
                all_object_labels = all_object_labels[0]
            else:
                all_object_boxes = torch.cat(all_object_boxes, dim=0)
                all_object_labels = torch.cat(all_object_labels, dim=0)
            all_batch_indices_object = torch.tensor(all_batch_indices_object, device=all_object_boxes.device)
        else:
            all_object_boxes = torch.empty((0, 4), device=next(iter(features.values())).device)
            all_object_labels = torch.empty((0,), device=next(iter(features.values())).device, dtype=torch.long)
            all_batch_indices_object = torch.empty((0,), device=next(iter(features.values())).device, dtype=torch.long)
        
        # Extraire les features RoI avec MultiScaleRoIAlign
        person_features = self._extract_roi_features(features, all_person_boxes, all_batch_indices_person, image_sizes)
        object_features = self._extract_roi_features(features, all_object_boxes, all_batch_indices_object, image_sizes)
        
        return {
            'person_features': person_features,
            'object_features': object_features,
            'person_boxes': all_person_boxes,
            'object_boxes': all_object_boxes,
            'object_labels': all_object_labels,
            'person_batch_indices': all_batch_indices_person,
            'object_batch_indices': all_batch_indices_object
        }
    
    def _extract_roi_features(self, features: Dict[str, torch.Tensor], 
                            boxes: torch.Tensor, 
                            batch_indices: torch.Tensor,
                            image_sizes: List[Tuple[int, int]]) -> torch.Tensor:
        """
        Extrait les features RoI pour les boxes données
        
        Args:
            features: Features de la FPN
            boxes: [N, 4] boxes normalisées
            batch_indices: [N] indices des images pour chaque box
            image_sizes: tailles des images
            
        Returns:
            roi_features: [N, 256, 7, 7]
        """
        if len(boxes) == 0:
            return torch.empty((0, 256, 7, 7), device=next(iter(features.values())).device)
        
        # Préparer les boxes pour RoIAlign (format: [batch_idx, x1, y1, x2, y2])
        roi_boxes = []
        for i, box in enumerate(boxes):
            batch_idx = batch_indices[i].item()
            h, w = image_sizes[batch_idx]
            # Dénormaliser les coordonnées
            x1, y1, x2, y2 = box * torch.tensor([w, h, w, h], device=box.device)
            roi_boxes.append([x1.item(), y1.item(), x2.item(), y2.item()])
        
        roi_boxes = torch.tensor(roi_boxes, device=boxes.device) 
        
        # Appliquer RoIAlign
        # print(roi_boxes)
        roi_features = self.roi_align(features, [roi_boxes], image_sizes)
        
        return roi_features

    # avoir les feautures HOI pour chaque image
    def _get_feateures_per_img(self, hoi_features: Dict[str, torch.Tensor], 
                            batch_idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """
        Retourne les features HOI pour une image donnée
        
        Args:
            hoi_features: dict de _extract_hoi_features
            batch_idx: indice de l'image dans le batch
            
        Returns:
            h_feats: [N_h, 256, 7, 7]
            o_feats: [N_o, 256, 7, 7]
            h_boxes: [N_h, 4]
            o_boxes: [N_o, 4]
        """
        person_mask = hoi_features['person_batch_indices'] == batch_idx
        object_mask = hoi_features['object_batch_indices'] == batch_idx
        
        h_feats = hoi_features['person_features'][person_mask]
        o_feats = hoi_features['object_features'][object_mask]
        h_boxes = hoi_features['person_boxes'][person_mask]
        o_boxes = hoi_features['object_boxes'][object_mask]
        
        return h_feats, o_feats, h_boxes, o_boxes

    # Ajout des outputs HOI dans les détections
    def _add_hoi_outputs(self, detections: List[Dict[str, torch.Tensor]], 
                        hoi_features: Dict[str, torch.Tensor]) -> List[Dict[str, torch.Tensor]]:
        """
        Ajoute les logits HOI et les boxes des paires dans les détections
        
        Args:
            detections: liste de détections de Mask R-CNN
            hoi_features: dict de _extract_hoi_features
            
        Returns:
            detections avec 'hoi_logits', 'pair_boxes' et 'objet_class' ajoutés
        """
        for batch_idx, detection in enumerate(detections):
            h_feats, o_feats, h_boxes, o_boxes = self._get_feateures_per_img(hoi_features, batch_idx)
            
            if h_feats.numel() == 0 or o_feats.numel() == 0:
                detection['hoi_logits'] = None  # torch.empty((0, 3), device=h_feats.device)
                detection['pair_boxes'] = None  # torch.empty((0, 8), device=h_feats.device)
                continue
            
            # Créer les paires pour la tête HOI
            hoi_logits, hoi_pair_boxes = self.hoi_head(h_feats, o_feats, h_boxes, o_boxes)

            # On remplace les logits HOI par les propss HOI
            # applique softmax sur les logits de dim [n,3]
            hoi_probs = torch.nn.functional.softmax(hoi_logits, dim=1)
            # on arrondie les probabilités à 2 décimales
            hoi_probs = torch.round(hoi_probs * 1000) / 1000
            # Ajouter la classe de l'objet principal (bicycle ou skateboard)
            main_object_class = self._get_main_object_class(hoi_probs, hoi_pair_boxes, detection)

            detection['object_class'] = main_object_class
            detection['hoi_logits'] = hoi_logits
            detection['hoi_probs'] = hoi_probs
            detection['pair_boxes'] = hoi_pair_boxes
        
        return detections

    # retrouver la classe de la paire HOI principale
    def _get_main_object_class(self, hoi_probs: torch.Tensor, paire_boxes, detections) -> torch.Tensor:
        """
        Retrouve la classe de l'objet (vélo (2) ou skate(41)) pour la paire HOI principale.
        Cette fonction est utilisée pour le post-traitement des détections HOI.
        
        Args:
            hoi_logits: [N_paires, 3] logits HOI
            paire_boxes: [N_paires, 8] boxes des paires (hx1, hy1, hx2, hy2, ox1, oy1, ox2, oy2)
            detections: liste de détections de Mask R-CNN
            
        Returns:
            Tensor de la classe de la paire principale (2 pour vélo, 41 pour skate)
        """
        if hoi_probs is None or paire_boxes is None:
            return torch.empty((0,), device=hoi_probs.device, dtype=torch.long)
        

        # Trouver l'indice de la paire avec le score HOI le plus élevé
        main_idx = hoi_probs[:, 1:].max(dim=1).values.argmax()
        
        # Récupérer les boxes de la paire principale
        main_pair_box = paire_boxes[main_idx]

        # Trouver la box de l'objet dans les détections
        bike_boxes = detections['boxes'][detections['labels'] == 2]
        skate_boxes = detections['boxes'][detections['labels'] == 41]
        if bike_boxes.numel() == 0 and skate_boxes.numel() == 0:
            return torch.empty((0,), device=hoi_probs.device)
        
        # Calculer l'IoU entre la box de l'objet de la paire et les boxes des objets détectés
        bike_iou = box_iou(bike_boxes, main_pair_box[4:8].unsqueeze(0)).squeeze(1)
        skate_iou = box_iou(skate_boxes, main_pair_box[4:8].unsqueeze(0)).squeeze(1)
        # Trouver la classe de l'objet avec le score IoU le plus élevé
        if bike_iou.numel() == 0:
            return torch.tensor(41, device=hoi_probs.device)
        elif skate_iou.numel() == 0:
            return torch.tensor(2, device=hoi_probs.device)
        elif bike_iou.max() > skate_iou.max():
            return torch.tensor(2, device=hoi_probs.device)
        elif bike_iou.max() <= skate_iou.max():
            return torch.tensor(2, device=hoi_probs.device)
        else:
            return torch.tensor(0, device=hoi_probs.device)