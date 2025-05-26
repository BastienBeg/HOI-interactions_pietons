import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.roi_heads import RoIHeads
from collections import OrderedDict
import numpy as np

class HOIHead(nn.Module):
    """
    Tête HOI à deux étapes :
    1. Sélection de la paire principale (attention mechanism)
    2. Classification de l'interaction (using/passif)
    """
    def __init__(self, in_channels=256, hidden_dim=512, num_interaction_classes=2):
        super(HOIHead, self).__init__()
        
        # === ÉTAPE 1: SÉLECTION DE PAIRE ===
        # Feature extraction pour la sélection
        self.pair_selector = nn.Sequential(
            nn.Linear(in_channels * 2 + 8, hidden_dim),  # features visuelles + spatiales
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)  # Score d'importance pour chaque paire
        )
        
        # === ÉTAPE 2: CLASSIFICATION D'INTERACTION ===
        # Branches séparées pour features visuelles
        self.human_branch = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        self.object_branch = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # Branch pour features spatiales détaillées
        self.spatial_branch = nn.Sequential(
            nn.Linear(12, hidden_dim // 2),  # Plus de features spatiales
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # Classificateur final d'interaction
        fusion_input = hidden_dim * 2 + hidden_dim // 2
        self.interaction_classifier = nn.Sequential(
            nn.Linear(fusion_input, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, num_interaction_classes)  # using vs passif
        )
        
    def compute_basic_spatial_features(self, human_boxes, object_boxes):
        """
        Features spatiales basiques pour la sélection de paire
        """
        hx1, hy1, hx2, hy2 = human_boxes.unbind(1)
        ox1, oy1, ox2, oy2 = object_boxes.unbind(1)
        
        # Centres et tailles
        hcx, hcy = (hx1 + hx2) / 2, (hy1 + hy2) / 2
        ocx, ocy = (ox1 + ox2) / 2, (oy1 + oy2) / 2
        hw, hh = hx2 - hx1, hy2 - hy1
        ow, oh = ox2 - ox1, oy2 - oy1
        
        # Features basiques pour sélection
        basic_features = torch.stack([
            torch.sqrt((ocx - hcx)**2 + (ocy - hcy)**2),  # Distance euclidienne
            (ocx - hcx) / hw,  # Offset x normalisé
            (ocy - hcy) / hh,  # Offset y normalisé
            ow * oh,  # Aire objet
            hw * hh,  # Aire humain
            torch.log(ow * oh + 1e-8),  # Log aire objet
            torch.log(hw * hh + 1e-8),  # Log aire humain
            ((hx2 > ox1) & (hx1 < ox2) & (hy2 > oy1) & (hy1 < oy2)).float()  # Overlap binaire
        ], dim=1)
        
        return basic_features
    
    def compute_detailed_spatial_features(self, human_box, object_box):
        """
        Features spatiales détaillées pour la classification d'interaction
        """
        hx1, hy1, hx2, hy2 = human_box.unbind(1)
        ox1, oy1, ox2, oy2 = object_box.unbind(1)
        
        # Centres et tailles
        hcx, hcy = (hx1 + hx2) / 2, (hy1 + hy2) / 2
        ocx, ocy = (ox1 + ox2) / 2, (oy1 + oy2) / 2
        hw, hh = hx2 - hx1, hy2 - hy1
        ow, oh = ox2 - ox1, oy2 - oy1
        
        # Calcul du chevauchement détaillé
        overlap_x1 = torch.max(hx1, ox1)
        overlap_y1 = torch.max(hy1, oy1)
        overlap_x2 = torch.min(hx2, ox2)
        overlap_y2 = torch.min(hy2, oy2)
        
        overlap_area = torch.clamp(overlap_x2 - overlap_x1, min=0) * torch.clamp(overlap_y2 - overlap_y1, min=0)
        union_area = hw * hh + ow * oh - overlap_area
        iou = overlap_area / (union_area + 1e-8)
        
        # Features détaillées
        detailed_features = torch.stack([
            (ocx - hcx) / hw,  # Offset x relatif
            (ocy - hcy) / hh,  # Offset y relatif
            torch.log(ow / hw + 1e-8),  # Ratio largeur
            torch.log(oh / hh + 1e-8),  # Ratio hauteur
            ow * oh / (hw * hh + 1e-8),  # Ratio d'aire
            iou,  # IoU
            overlap_area / (hw * hh + 1e-8),  # Fraction humain couverte
            overlap_area / (ow * oh + 1e-8),  # Fraction objet couverte
            torch.sqrt((ocx - hcx)**2 + (ocy - hcy)**2) / torch.sqrt(hw**2 + hh**2),  # Distance normalisée
            (ocy - hcy) / torch.sqrt(hw**2 + hh**2),  # Position verticale relative
            (ocx - hcx) / torch.sqrt(hw**2 + hh**2),  # Position horizontale relative
            torch.log(torch.sqrt((ocx - hcx)**2 + (ocy - hcy)**2) + 1e-8)  # Log distance
        ], dim=1)
        
        return detailed_features
    
    def select_main_pair(self, human_features, object_features, human_boxes, object_boxes):
        """
        Sélectionne la paire humain-objet principale using attention mechanism
        """
        if len(human_features) == 0 or len(object_features) == 0:
            return None, None, None, None, None
        
        # Calculer les scores pour toutes les paires possibles
        pair_scores = []
        # pair_indices = []
        pair_features = []
        
        for h_idx in range(len(human_features)):
            for o_idx in range(len(object_features)):
                # Features de la paire
                h_feat = human_features[h_idx:h_idx+1]
                o_feat = object_features[o_idx:o_idx+1]
                h_box = human_boxes[h_idx:h_idx+1]
                o_box = object_boxes[o_idx:o_idx+1]
                
                # Features spatiales basiques
                spatial_feat = self.compute_basic_spatial_features(h_box, o_box)
                
                # Concaténer toutes les features pour la sélection
                combined_feat = torch.cat([h_feat, o_feat, spatial_feat], dim=1)
                
                # Score d'importance de cette paire
                score = self.pair_selector(combined_feat)
                
                pair_scores.append(score)
                # pair_indices.append((h_idx, o_idx))
                pair_features.append((h_feat, o_feat, h_box, o_box))
        
        if not pair_scores:
            return None, None, None, None, None
        
        # Sélectionner la paire avec le score le plus élevé
        pair_scores = torch.cat(pair_scores, dim=0)
        best_pair_idx = torch.argmax(pair_scores).item()
        
        # best_h_idx, best_o_idx = pair_indices[best_pair_idx]
        best_h_feat, best_o_feat, best_h_box, best_o_box = pair_features[best_pair_idx]
        
        return best_h_feat, best_o_feat, best_h_box, best_o_box, pair_scores[best_pair_idx]
    
    def forward(self, human_features, object_features, human_boxes, object_boxes):
        """
        Forward pass complet : sélection + classification
        """
        # ÉTAPE 1: Sélectionner la paire principale
        main_h_feat, main_o_feat, main_h_box, main_o_box, selection_score = self.select_main_pair(
            human_features, object_features, human_boxes, object_boxes
        )
        
        if main_h_feat is None:
            # Pas de paire trouvée
            return {
                'interaction_logits': None,
                'selection_score': None,
                'has_interaction': False
            }
        
        # ÉTAPE 2: Classifier l'interaction de la paire sélectionnée
        h_feat = self.human_branch(main_h_feat)
        o_feat = self.object_branch(main_o_feat)
        
        # Features spatiales détaillées
        detailed_spatial = self.compute_detailed_spatial_features(main_h_box, main_o_box)
        s_feat = self.spatial_branch(detailed_spatial)
        
        # Classification finale
        combined = torch.cat([h_feat, o_feat, s_feat], dim=1)
        interaction_logits = self.interaction_classifier(combined)
        
        return {
            'interaction_logits': interaction_logits,
            'selection_score': selection_score,
            'has_interaction': True,
            'selected_pair': {
                'human_box': main_h_box,
                'object_box': main_o_box
            }
        }

class HOIMaskRCNN(nn.Module):
    """
    Mask R-CNN modifié pour la détection HOI avec sélection de paire unique
    """
    def __init__(self, num_interaction_classes=2, freeze_backbone=True):
        super(HOIMaskRCNN, self).__init__()
        
        # Modèle Mask R-CNN pré-entraîné
        self.maskrcnn = maskrcnn_resnet50_fpn(pretrained=True)
        
        # Geler le backbone si demandé
        if freeze_backbone:
            self.freeze_detection_components()
        
        # Ajouter la tête HOI à deux étapes
        self.hoi_head = HOIHead(
            in_channels=256,
            num_interaction_classes=num_interaction_classes
        )
        
        # Classes d'objets importantes (COCO)
        self.person_class = 1
        self.bike_class = 2
        self.skateboard_class = 41
        
    def freeze_detection_components(self):
        """Gèle tous les composants du Mask R-CNN original"""
        for param in self.maskrcnn.parameters():
            param.requires_grad = False
            
    def unfreeze_detection_components(self):
        """Dégèle les composants (pour fine-tuning complet si besoin)"""
        for param in self.maskrcnn.parameters():
            param.requires_grad = True
    
    def extract_object_features(self, detections, threshold=0.5):
        """
        Extrait les features des humains et objets séparément
        """
        all_human_features = []
        all_object_features = []
        all_human_boxes = []
        all_object_boxes = []
        
        for img_idx, detection in enumerate(detections):
            boxes = detection['boxes']
            labels = detection['labels']
            scores = detection['scores']
            
            # Filtrer par score de confiance
            valid_mask = scores > threshold
            boxes = boxes[valid_mask]
            labels = labels[valid_mask]
            scores = scores[valid_mask]
            
            if len(boxes) == 0:
                continue
            
            # Séparer humains et objets
            person_mask = labels == self.person_class
            bike_mask = labels == self.bike_class
            skateboard_mask = labels == self.skateboard_class
            object_mask = bike_mask | skateboard_mask
            
            # Features simulées (à remplacer par les vraies features du RoI pooling)
            # Dans une vraie implémentation, extraire depuis les features maps
            device = boxes.device
            
            # Humains
            if person_mask.any():
                num_persons = person_mask.sum().item()
                human_features = torch.randn(num_persons, 256, device=device)
                human_boxes = boxes[person_mask]
                all_human_features.append(human_features)
                all_human_boxes.append(human_boxes)
            
            # Objets
            if object_mask.any():
                num_objects = object_mask.sum().item()
                object_features = torch.randn(num_objects, 256, device=device)
                object_boxes = boxes[object_mask]
                all_object_features.append(object_features)
                all_object_boxes.append(object_boxes)
        
        # Concaténer toutes les features
        if all_human_features and all_object_features:
            human_features = torch.cat(all_human_features, dim=0)
            object_features = torch.cat(all_object_features, dim=0)
            human_boxes = torch.cat(all_human_boxes, dim=0)
            object_boxes = torch.cat(all_object_boxes, dim=0)
            
            return human_features, object_features, human_boxes, object_boxes
        
        return None, None, None, None
    
    def forward(self, images, targets=None):
        """
        Forward pass complet
        """
        # Détection d'objets avec Mask R-CNN
        if self.training and targets is not None:
            # Mode entraînement
            maskrcnn_output = self.maskrcnn(images, targets)
            
            # Pour obtenir les détections, faire un forward sans gradient
            with torch.no_grad():
                self.maskrcnn.eval()
                detections = self.maskrcnn(images)
                self.maskrcnn.train()
        else:
            # Mode inférence
            detections = self.maskrcnn(images)
        
        # Extraire les features des objets
        human_features, object_features, human_boxes, object_boxes = self.extract_object_features(detections)
        
        # Prédiction HOI
        if human_features is not None and object_features is not None:
            hoi_output = self.hoi_head(human_features, object_features, human_boxes, object_boxes)
        else:
            hoi_output = {
                'interaction_logits': None,
                'selection_score': None,
                'has_interaction': False
            }
        
        # Résultat final
        result = {
            'detections': detections,
            'hoi_prediction': hoi_output
        }
        
        # Calculer les pertes en mode entraînement
        if self.training and targets is not None:
            losses = {}
            
            # Pertes de détection (si disponibles)
            if isinstance(maskrcnn_output, dict):
                losses.update(maskrcnn_output)
            
            # Perte HOI
            if hoi_output['has_interaction'] and targets:
                hoi_loss = self.compute_hoi_loss(hoi_output, targets)
                losses['hoi_loss'] = hoi_loss
            
            result['losses'] = losses
        
        return result
    
    def compute_hoi_loss(self, hoi_output, targets):
        """
        Calcule la perte pour la classification HOI
        Une seule interaction par image
        """
        if not hoi_output['has_interaction']:
            return torch.tensor(0.0, device=targets[0]['boxes'].device)
        
        # Récupérer le label HOI du target (assuming batch size = 1 pour simplifier)
        target_interaction = targets[0]['hoi_label']  # 0: using, 1: passif
        
        # Perte de classification
        interaction_loss = F.cross_entropy(
            hoi_output['interaction_logits'], 
            target_interaction.unsqueeze(0)
        )
        
        return interaction_loss

# Fonction utilitaire pour créer le modèle
def create_hoi_model(num_interaction_classes=2, freeze_backbone=True):
    """
    Crée le modèle HOI Mask R-CNN avec sélection de paire unique
    """
    model = HOIMaskRCNN(
        num_interaction_classes=num_interaction_classes, 
        freeze_backbone=freeze_backbone
    )
    return model

# Exemple d'utilisation
if __name__ == "__main__":
    # Créer le modèle
    model = create_hoi_model(num_interaction_classes=2, freeze_backbone=True)
    
    # Mode évaluation pour test
    model.eval()
    
    # Images d'exemple
    images = [torch.randn(3, 800, 600)]
    
    # Forward pass
    with torch.no_grad():
        output = model(images)
    
    print("Détections:", len(output['detections']))
    print("HOI Prediction:", output['hoi_prediction']['has_interaction'])
    if output['hoi_prediction']['has_interaction']:
        print("Interaction logits:", output['hoi_prediction']['interaction_logits'])
        print("Selection score:", output['hoi_prediction']['selection_score'])