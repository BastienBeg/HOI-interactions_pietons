import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.roi_heads import RoIHeads
from torchvision.ops import MultiScaleRoIAlign
from torchvision.models.detection.image_list import ImageList
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from collections import OrderedDict
import torchvision.transforms as T


class HOIHead(nn.Module):
    """
    Tête HOI pour la classification d'interactions humain-objet
    Simplifiée pour une seule paire par image
    """
    def __init__(self, roi_feature_dim=1024, hidden_dim=512):
        super(HOIHead, self).__init__()
        self.roi_feature_dim = roi_feature_dim  # Dimension des features ROI de Mask R-CNN
        self.hidden_dim = hidden_dim
        
        # Réseaux pour traiter les features ROI individuelles
        self.human_fc = nn.Sequential(
            nn.Linear(roi_feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )
        
        self.object_fc = nn.Sequential(
            nn.Linear(roi_feature_dim, hidden_dim), 
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )
        
        # Encodage spatial des positions relatives
        self.spatial_fc = nn.Sequential(
            nn.Linear(8, 64),  # 8 features spatiales
            nn.ReLU(inplace=True),
            nn.Linear(64, 128),
            nn.ReLU(inplace=True)
        )
        
        # Mécanisme d'attention pour sélection de paires (simplifié)
        self.attention_fc = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 128, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 1)
        )
        
        # Classificateur final pour l'interaction
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 128, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 2)  # using / passif
        )
        
    def compute_spatial_features(self, human_boxes, object_boxes):
        """
        Calcule les features spatiales entre les boxes humain et objet
        """
        h_x1, h_y1, h_x2, h_y2 = human_boxes.unbind(1)
        o_x1, o_y1, o_x2, o_y2 = object_boxes.unbind(1)
        
        # Features spatiales: positions et tailles des deux boxes
        spatial_features = torch.stack([
            h_x1, h_y1, h_x2 - h_x1, h_y2 - h_y1,  # human box
            o_x1, o_y1, o_x2 - o_x1, o_y2 - o_y1   # object box
        ], dim=1)
        
        return spatial_features
    
    def forward(self, human_features, object_features, human_boxes, object_boxes):
        """
        Forward pass optimisé pour une paire principale par image
        """
        N_humans = human_features.size(0)
        N_objects = object_features.size(0)
        
        if N_humans == 0 or N_objects == 0:
            return torch.empty((0, 2), device=human_features.device), torch.empty((0,), device=human_features.device)
        
        # Traitement des features individuelles
        human_processed = self.human_fc(human_features)
        object_processed = self.object_fc(object_features)
        
        # Création de toutes les paires possibles
        human_expanded = human_processed.unsqueeze(1).expand(-1, N_objects, -1)
        object_expanded = object_processed.unsqueeze(0).expand(N_humans, -1, -1)
        
        human_boxes_expanded = human_boxes.unsqueeze(1).expand(-1, N_objects, -1)
        object_boxes_expanded = object_boxes.unsqueeze(0).expand(N_humans, -1, -1)
        
        # Reshape pour traiter toutes les paires
        N_pairs = N_humans * N_objects
        human_pairs = human_expanded.reshape(N_pairs, -1)
        object_pairs = object_expanded.reshape(N_pairs, -1)
        human_boxes_pairs = human_boxes_expanded.reshape(N_pairs, -1)
        object_boxes_pairs = object_boxes_expanded.reshape(N_pairs, -1)
        
        # Calcul des features spatiales
        spatial_features = self.compute_spatial_features(human_boxes_pairs, object_boxes_pairs)
        spatial_encoded = self.spatial_fc(spatial_features)
        
        # Concaténation des features pour chaque paire
        pair_features = torch.cat([human_pairs, object_pairs, spatial_encoded], dim=1)
        
        # Calcul des scores d'attention (pour sélectionner la meilleure paire)
        attention_logits = self.attention_fc(pair_features).squeeze(1)
        attention_weights = F.softmax(attention_logits, dim=0)
        
        # Classification des interactions pour toutes les paires
        interaction_logits = self.classifier(pair_features)
        
        return interaction_logits, attention_weights


class ModifiedMaskRCNN(nn.Module):
    """
    Mask R-CNN modifié pour traiter des listes de tenseurs et intégrer la tête HOI
    """
    def __init__(self, pretrained=True, num_classes=91):
        super(ModifiedMaskRCNN, self).__init__()
        
        # Chargement du modèle Mask R-CNN pré-entraîné
        self.maskrcnn = maskrcnn_resnet50_fpn(pretrained=pretrained)
        
        # Gel des paramètres de Mask R-CNN
        for param in self.maskrcnn.parameters():
            param.requires_grad = False
        
        # Classes d'intérêt COCO
        self.person_class_id = 1   # COCO class ID pour 'person'
        self.bicycle_class_id = 2  # COCO class ID pour 'bicycle' 
        self.skateboard_class_id = 41  # COCO class ID pour 'skateboard'
        
        # Tête HOI (les features ROI de Mask R-CNN ResNet50 sont de dimension 1024)
        self.hoi_head = HOIHead(roi_feature_dim=1024, hidden_dim=512)
        
        # Transform pour harmoniser les tailles d'images
        self.transform = GeneralizedRCNNTransform(
            min_size=800, max_size=1333,
            image_mean=[0.485, 0.456, 0.406],
            image_std=[0.229, 0.224, 0.225]
        )
        
        # Seuils
        self.detection_threshold = 0.5
        
        # Loss pour HOI
        self.hoi_loss_fn = nn.CrossEntropyLoss()
        
    def extract_roi_features(self, features, proposals, image_shapes):
        """
        Extrait les features ROI en utilisant le ROI pooler de Mask R-CNN
        """
        roi_pooler = self.maskrcnn.roi_heads.box_roi_pool
        roi_features = roi_pooler(features, proposals, image_shapes)
        
        # Passage dans le box head pour obtenir les features finales
        roi_features = roi_features.flatten(start_dim=1)
        roi_features = self.maskrcnn.roi_heads.box_head(roi_features)
        
        return roi_features
    
    def filter_detections_by_class(self, boxes, labels, scores, target_classes):
        """
        Filtre les détections par classe et seuil de confiance
        """
        mask = (scores > self.detection_threshold) & torch.isin(labels, target_classes)
        return boxes[mask], labels[mask], scores[mask], mask
    
    def forward(self, images, targets=None):
        """
        Forward pass acceptant une liste de tenseurs (C,H,W)
        """
        # Conversion des tenseurs individuels en ImageList
        if isinstance(images, list):
            # Application du transform pour harmoniser les tailles
            images, targets = self.transform(images, targets)
        
        if self.training and targets is None:
            raise ValueError("En mode entraînement, targets ne peut pas être None")
        
        # Passage dans Mask R-CNN pour obtenir les détections
        with torch.no_grad():
            # Extraction des features du backbone
            features = self.maskrcnn.backbone(images.tensors)
            
            # Génération des proposals
            proposals, proposal_losses = self.maskrcnn.rpn(images, features, targets)
            
            # Détections finales
            detections, detector_losses = self.maskrcnn.roi_heads(features, proposals, images.image_sizes, targets)
        
        # Classes d'objets d'intérêt (bicycle + skateboard)
        target_classes = torch.tensor([self.person_class_id, self.bicycle_class_id, self.skateboard_class_id], 
                                    device=next(self.parameters()).device)
        
        if not self.training:
            # Mode évaluation
            results = []
            
            for i, detection in enumerate(detections):
                boxes = detection['boxes']
                labels = detection['labels'] 
                scores = detection['scores']
                
                # Filtrage des détections pertinentes
                filtered_boxes, filtered_labels, filtered_scores, mask = self.filter_detections_by_class(
                    boxes, labels, scores, target_classes
                )
                
                if len(filtered_boxes) == 0:
                    results.append({
                        'boxes': filtered_boxes,
                        'labels': filtered_labels,
                        'scores': filtered_scores,
                        'hoi_predictions': torch.empty((0, 2), device=boxes.device),
                        'attention_weights': torch.empty((0,), device=boxes.device)
                    })
                    continue
                
                # Séparation humains/objets
                human_mask = filtered_labels == self.person_class_id
                object_mask = (filtered_labels == self.bicycle_class_id) | (filtered_labels == self.skateboard_class_id)
                
                human_boxes = filtered_boxes[human_mask]
                object_boxes = filtered_boxes[object_mask]
                
                if len(human_boxes) == 0 or len(object_boxes) == 0:
                    results.append({
                        'boxes': filtered_boxes,
                        'labels': filtered_labels, 
                        'scores': filtered_scores,
                        'hoi_predictions': torch.empty((0, 2), device=boxes.device),
                        'attention_weights': torch.empty((0,), device=boxes.device)
                    })
                    continue
                
                # Extraction des features ROI
                human_proposals = [human_boxes]
                object_proposals = [object_boxes]
                
                human_features = self.extract_roi_features(features, human_proposals, [images.image_sizes[i]])
                object_features = self.extract_roi_features(features, object_proposals, [images.image_sizes[i]])
                
                # Prédiction HOI
                hoi_logits, attention_weights = self.hoi_head(
                    human_features, object_features, human_boxes, object_boxes
                )
                
                results.append({
                    'boxes': filtered_boxes,
                    'labels': filtered_labels,
                    'scores': filtered_scores, 
                    'hoi_predictions': hoi_logits,
                    'attention_weights': attention_weights,
                    'human_boxes': human_boxes,
                    'object_boxes': object_boxes
                })
            
            return results
        
        else:
            # Mode entraînement - calcul des losses HOI
            total_hoi_loss = 0.0
            valid_samples = 0
            
            for i, (detection, target) in enumerate(zip(detections, targets)):
                if 'hoi_label' not in target:
                    continue
                    
                boxes = detection['boxes']
                labels = detection['labels']
                scores = detection['scores']
                
                # Filtrage des détections pertinentes  
                filtered_boxes, filtered_labels, filtered_scores, mask = self.filter_detections_by_class(
                    boxes, labels, scores, target_classes
                )
                
                if len(filtered_boxes) == 0:
                    continue
                
                # Séparation humains/objets
                human_mask = filtered_labels == self.person_class_id
                object_mask = (filtered_labels == self.bicycle_class_id) | (filtered_labels == self.skateboard_class_id)
                
                human_boxes = filtered_boxes[human_mask]
                object_boxes = filtered_boxes[object_mask]
                
                if len(human_boxes) == 0 or len(object_boxes) == 0:
                    continue
                    
                # Extraction des features ROI
                human_proposals = [human_boxes]
                object_proposals = [object_boxes]
                
                human_features = self.extract_roi_features(features, human_proposals, [images.image_sizes[i]])
                object_features = self.extract_roi_features(features, object_proposals, [images.image_sizes[i]])
                
                # Prédiction HOI
                hoi_logits, attention_weights = self.hoi_head(
                    human_features, object_features, human_boxes, object_boxes
                )
                
                if hoi_logits.size(0) > 0:
                    # Pour l'entraînement, on utilise la paire avec le plus fort poids d'attention
                    # comme approximation de la "vraie" paire annotée
                    best_pair_idx = torch.argmax(attention_weights)
                    best_pair_logits = hoi_logits[best_pair_idx].unsqueeze(0)
                    
                    # Conversion du label HOI
                    hoi_label = target['hoi_label']  # 'using' ou 'passif' 
                    if hoi_label == 'using':
                        label_tensor = torch.tensor([0], device=hoi_logits.device)
                    else:  # 'passif'
                        label_tensor = torch.tensor([1], device=hoi_logits.device)
                    
                    # Calcul de la loss
                    loss = self.hoi_loss_fn(best_pair_logits, label_tensor)
                    total_hoi_loss += loss
                    valid_samples += 1
            
            # Retour des losses
            losses = {}
            if valid_samples > 0:
                losses['hoi_loss'] = total_hoi_loss / valid_samples
            else:
                losses['hoi_loss'] = torch.tensor(0.0, requires_grad=True, device=next(self.parameters()).device)
            
            return losses


def create_hoi_maskrcnn(pretrained=True):
    """
    Crée une instance du modèle HOI Mask R-CNN
    """
    model = ModifiedMaskRCNN(pretrained=pretrained)
    return model


# Exemple d'utilisation avec liste de tenseurs
if __name__ == "__main__":
    # Création du modèle
    model = create_hoi_maskrcnn(pretrained=True)
    
    # Test en mode évaluation avec liste de tenseurs de tailles différentes
    model.eval()
    images = [
        torch.randn(3, 400, 600),  # Image 1
        torch.randn(3, 500, 800),  # Image 2 (taille différente)
    ]
    
    with torch.no_grad():
        results = model(images)
    
    print("Modèle HOI Mask R-CNN créé avec succès!")
    print(f"Nombre de résultats: {len(results)}")
    
    # Test en mode entraînement
    # model.train()
    # targets = [
    #     {'hoi_label': 'using'},
    #     {'hoi_label': 'passif'}
    # ]
    
    # losses = model(images, targets)
    # print(f"Loss HOI: {losses['hoi_loss']:.4f}")