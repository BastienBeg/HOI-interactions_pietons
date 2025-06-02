import mask_rcnn as mk
import torch 
import torchvision.transforms as T
from PIL import Image
from custom_dl import create_hoi_dataloader
from matplotlib import pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import confusion_matrix
import numpy as np
from torchvision.ops import box_iou
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay
# Import bastien


# Import Oscar


# Fin import


# renvoie le data loader de validation
def get_val_loader(dataset_path, root_dir, split_ratio = 0.3, batch_size = 4, random_seed = 42) :
    
    full_dataloader, full_dataset = create_hoi_dataloader(dataset_path, root_dir)

    val_size = int(split_ratio * len(full_dataset))
    train_size = len(full_dataset) - val_size

    train_dataset, val_dataset = random_split(
                full_dataset, 
                [train_size, val_size],
                generator=torch.Generator().manual_seed(random_seed)  # Pour la reproductibilité
            )

    val_loader = DataLoader(
                val_dataset, 
                batch_size=batch_size, 
                shuffle=False,
                collate_fn=full_dataloader.collate_fn if hasattr(full_dataloader, 'collate_fn') else None
            )
    return val_loader

# rnvoie les dataloaders filtré sur les classes vélo et skate
def get_dataloader_filtered(val_dataloader):
    """
    filtre un dataloader initial pour en renvoyer deux, une pour le vélo et une pour le skate
    """
    bike_dataloader = []
    skate_dataloader = []

    for images, targets in val_dataloader:
        for i, target in enumerate(targets):
            if target['object_type'] == 2:  # 2 pour vélo
                bike_dataloader.append((images[i], target))
            elif target['object_type'] == 41:  # 41 pour skate
                skate_dataloader.append((images[i], target))
    # Convertir les listes en DataLoader
    bike_dataloader = DataLoader(bike_dataloader, batch_size=1, shuffle=False, collate_fn=val_dataloader.collate_fn if hasattr(val_dataloader, 'collate_fn') else None)
    skate_dataloader = DataLoader(skate_dataloader, batch_size=1, shuffle=False, collate_fn=val_dataloader.collate_fn if hasattr(val_dataloader, 'collate_fn') else None)

    return bike_dataloader, skate_dataloader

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

# - Matrices de confusions
def get_matrix_confusion(dataloader, model, device):
    """
    Calcule la matrice de confusion pour un dataloader donné
    Renvoie la matrice de confusion
    """


    all_labels = []
    all_preds = []

    model.eval()
    with torch.no_grad():
        i = 0
        for images, targets in tqdm(dataloader):
            images = [img.to(device) for img in images]
            outputs = model(images)

            for target, output in zip(targets, outputs):
                # -- Ajout de la prédiction uniquement si c'est la bonne paire
                if 'hoi_probs' not in output or 'pair_boxes' not in output:
                    continue
                hoi_probs = output['hoi_probs']
                main_idx = hoi_probs[:, 1:].max(dim=1).values.argmax()
                
                # on verifie que la boxe correspond à celle du label
                most_likely_boxe = find_matching_pair(output['pair_boxes'], target['boxes'][0], target['boxes'][1])
                # print(f"Most likely box index: {most_likely_boxe}, Main index: {main_idx}")
                # print(f"hoi_probs: {hoi_probs}")
                # print(f"Boxes: {output['pair_boxes']}")
                # print(f"Target boxes: {target['boxes']}")
                # print()
                # print()
                if main_idx == most_likely_boxe: # On vérifie que les coordonnées sont les mêmes
                    all_preds.append(torch.argmax(hoi_probs[main_idx]).item()) # si la bonne paire est prédite on ajoute la prédiction
                else:
                    all_preds.append(0) # ajout de not concerned si la mauvaise paire est prédite
                
                # -- Ajout du label
                all_labels.append(target["hoi_label"].item())
            i += 1
            # if i > 100:
            #     break


    # Calcul de la matrice de confusion
    cm = confusion_matrix(all_labels, all_preds)
    # affichage de la matrice de confusion
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Not concerned', 'Using', 'Passive'], yticklabels=['Not concerned', 'Using', 'Passive'])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    # sauvegarde du graphique
    plt.savefig("confusion_matrix.png")
    plt.show()
    
    return cm

# - Affichage des curves à partir du csv de résultats
#---corp de la fonction-----

#---------------------------

# - Affichage des images avec des erreurs
#---corp de la fonction-----

#---------------------------

# - faire une inférence sur une image (avec une belle présentation des résultats)
#---corp de la fonction-----
def inference_image(image, model, device):
    """
    Effectue une inférence sur une image donnée et affiche les résultats
    """
    output = model([image.to(device)])
    output = output[0]  # On prend le premier élément du batch

#---------------------------

if __name__ == "__main__":
    # Exemple d'utilisation
    dataset_path = "../data/dataset.json"
    root_dir = "../data"
    file_path = "../model/checkpoint_epoch_067.pth"
    val_loader = get_val_loader(dataset_path, root_dir)

    # Charger le modèle
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_file = torch.load(file_path, map_location=device)

    model = mk.MaskRCNNWithHOI()
    print(f"📂 Chargement du modèle: {file_path}")
    model.load_state_dict(model_file['model_state_dict'])
    model.eval()

    # Obtenir les dataloaders filtrés
    bike_loader, skate_loader = get_dataloader_filtered(val_loader)

    # Calculer la matrice de confusion pour le vélo
    # bike_cm = get_matrix_confusion(bike_loader, model, device)
    
    # Calculer la matrice de confusion pour le skate
    skate_cm = get_matrix_confusion(skate_loader, model, device)