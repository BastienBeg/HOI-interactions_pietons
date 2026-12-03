import json
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
import numpy as np
import os
from torchvision.ops import box_iou

class HOIDataset(Dataset):
    def __init__(self, json_file, root_dir, transform=None):
        """
        Dataset pour la détection d'interactions humain-objet (HOI)
        
        Args:
            json_file (string): Chemin vers le fichier JSON contenant les annotations
            root_dir (string): Répertoire racine contenant les images
            transform (callable, optional): Transformations à appliquer aux images
        """
        with open(json_file, 'r') as f:
            self.data = json.load(f)
        
        self.root_dir = root_dir
        self.transform = transform
        self.image_ids = list(self.data.keys())
        
        # Mapping des labels et types d'objets
        self.label_to_idx = {'using': 1, 'passif': 2}
        self.type_to_idx = {'bicycle': 2, 'skateboard': 41}
        self.idx_to_label = {v: k for k, v in self.label_to_idx.items()}
        self.idx_to_type = {v: k for k, v in self.type_to_idx.items()}
    
    def __len__(self):
        return len(self.image_ids)
    
    def __getitem__(self, idx):
        # Récupérer l'ID de l'image
        image_id = self.image_ids[idx]
        sample_data = self.data[image_id]
        
        # Charger l'image
        img_path = os.path.join(self.root_dir, sample_data['chemin_image'])
        image = Image.open(img_path).convert('RGB')
        
        # Obtenir les dimensions originales de l'image
        img_width, img_height = image.size
        
        # Extraire les bounding boxes
        masques = sample_data['masques']
        
        # Récupérer la bbox de la personne (première personne trouvée)
        person_bbox = None
        if 'person' in masques and len(masques['person']) > 0:
            person_bbox = masques['person'][0]['bbox']
        
        # Récupérer la bbox de l'objet (bicycle ou skateboard)
        object_bbox = None
        object_type = sample_data['type_image']
        if object_type in masques and len(masques[object_type]) > 0:
            object_bbox = masques[object_type][0]['bbox']
        
        # Convertir les bounding boxes normalisées en coordonnées absolues toujours normalisées
        def normalize_to_absolute_normalize(bbox, width, height):
            x, y, w, h = bbox
            return [
                x,           # x_min
                y,          # y_min
                (x + w),     # x_max
                (y + h)      # y_max
            ]
        
        boxes = []
        labels = []
        

        if person_bbox:
            person_box = normalize_to_absolute_normalize(person_bbox, img_width, img_height)
            boxes.append(person_box)
            labels.append(1)  # Label 1 pour "person"
        
        if object_bbox:
            object_box = normalize_to_absolute_normalize(object_bbox, img_width, img_height)
            boxes.append(object_box)
            # Label 2 pour bicycle, 41 pour skateboard
            obj_label = 2 if object_type == 'bicycle' else 41 # 41 pour skateboard
            labels.append(obj_label)
        
        # Convertir en tenseurs
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        
        # Préparer les données pour Mask R-CNN
        target = {
            'boxes': boxes,
            'labels': labels,
            'image_id': torch.tensor([int(image_id)]),
            'iscrowd': torch.zeros((len(boxes),), dtype=torch.int64),
            # Informations spécifiques à HOI
            'hoi_label': torch.tensor(self.label_to_idx[sample_data['label']]),
            'object_type': torch.tensor(self.type_to_idx[object_type])
        }
        
        # Appliquer les transformations si spécifiées
        if self.transform:
            image = self.transform(image)
        else:
            # Transformation par défaut pour PyTorch
            transform = transforms.Compose([
                transforms.ToTensor(),
            ])
            image = transform(image)
        
        return image, target

def collate_fn(batch):
    """
    Fonction de collate personnalisée pour gérer les batches de tailles variables
    """
    images, targets = zip(*batch)
    return list(images), list(targets)

def create_hoi_dataloader(json_file, root_dir, batch_size=4, shuffle=True, num_workers=2):
    """
    Crée un DataLoader pour le dataset HOI
    
    Args:
        json_file: Chemin vers le fichier JSON
        root_dir: Répertoire racine des images
        batch_size: Taille du batch
        shuffle: Mélanger les données
        num_workers: Nombre de workers pour le chargement
    
    Returns:
        DataLoader configuré pour Mask R-CNN
    """
    
    # Transformations pour l'entraînement
    train_transforms = transforms.Compose([
        transforms.ToTensor(),
        # Normalisation standard pour les modèles pré-entraînés
        # transforms.Normalize(mean=[0.485, 0.456, 0.406], 
        #                    std=[0.229, 0.224, 0.225])
    ])
    
    dataset = HOIDataset(json_file, root_dir, transform=train_transforms)
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return dataloader, dataset

# Fonction pour calculer les targets HoI à partir du dataset

def find_matching_pair(pair_boxes, gt_h_box, gt_o_box):
    """
    Prends les boîtes de paires et les boîtes de la ground truth, et trouve l'index de la paire
    qui correspond à la paire (gt_h_box, gt_o_box).
    Args:
        pair_boxes: Tenseur de boîtes de paires, forme [N_paires, 8]
        gt_h_box: Boîte de la ground truth pour le humain, forme [4]
        gt_o_box: Boîte de la ground truth pour l'objet, forme [4]
    Returns:
        best_idx: Index de la paire qui correspond le mieux à (gt_h_box, gt_o_box)
    """
    best_idx = -1
    best_iou = 0.0
    for i, pair_box in enumerate(pair_boxes):
        h_box = pair_box[:4]  # [x1, y1, x2, y2]
        o_box = pair_box[4:]  # [x1, y1, x2, y2]

        # Calculer l'IoU entre la boîte humaine et la boîte de la ground truth
        iou_h = box_iou(h_box.unsqueeze(0), gt_h_box.unsqueeze(0)).item()
        # Calculer l'IoU entre la boîte objet et la boîte de la ground truth
        iou_o = box_iou(o_box.unsqueeze(0), gt_o_box.unsqueeze(0)).item()

        # On prend le minimum des deux IoU pour considérer la paire comme correspondante
        if iou_h > 0.5 and iou_o > 0.5:  # seuil IoU de 0.5
            if iou_h + iou_o > best_iou:
                best_iou = iou_h + iou_o
                best_idx = i
    return best_idx

def create_target(output, target):
    """
    prend les sorties du modèle et les target brut du dataset, pour créer la liste des vrais classes
    pour chaque paire (human, object)
    Args:
        output: sortie du modèle, dictionnaire avec 'hoi_logits' et 'boxes'
        target: cible brute du dataset, dictionnaire avec 'boxes', 'labels', etc.
    Returns:
        hoi_labels: liste des labels HOI pour chaque paire (human, object)
    """
    device = output["hoi_logits"].device 
    nb_paires = output["hoi_logits"].shape[0]
    hoi_labels = torch.zeros(nb_paires, dtype=torch.int64, device=device)
    paire_boxes = output["pair_boxes"]  # [N_paires, 8]
    gt_h_boxe = target["boxes"][0] # [N_humains, 4]
    gt_o_boxe = target["boxes"][1] # [N_objets, 4]
    gt_label = target["hoi_label"] # si gt_label = 1 alors using, si 2 alors passif
    pair_idx = find_matching_pair(paire_boxes, gt_h_boxe, gt_o_boxe)
    if pair_idx != -1:
        hoi_labels[pair_idx] = gt_label  # On met le label de la paire correspondante
    return hoi_labels
