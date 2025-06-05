import mask_rcnn as mk
import torch 
import torchvision.transforms as T
from PIL import Image
from custom_dl import create_hoi_dataloader, create_target
from matplotlib import pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import confusion_matrix
import numpy as np
from torchvision.ops import box_iou
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay
# Import bastien
import pandas as pd
from tqdm import tqdm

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
                # hoi_probs = output['hoi_probs']
                hoi_probs = output['hoi_logits']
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


# Matrices de confusion sur les bonnes paires
def get_matrix_confusion_on_right_pair(dataloader, model, device):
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
                
                # on prend la paire qui correspond à la paire de la ground truth
                main_pair = find_matching_pair(output['pair_boxes'], target['boxes'][0], target['boxes'][1])
                prob_mais_pair = hoi_probs[main_pair]
                
                all_preds.append(torch.argmax(prob_mais_pair).item()) # si la bonne paire est prédite on ajoute la prédiction
                
                # -- Ajout du label
                all_labels.append(target["hoi_label"].item())
            # i += 1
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
def plot_loss_curves_from_csv(csv_path):
    """
    affiche les courbes de loss (train et val)
    """
    df = pd.read_csv(csv_path)
    epochs = df['epoch']
    
    plt.figure(figsize=(6, 6))
    
    # Courbe de loss d'entraînement
    plt.plot(epochs, df['train_loss'], label='Train Loss', color='blue')
    plt.plot(epochs, df['val_loss'], label='Validation Loss', color='orange')
    plt.title('Loss Curves')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.show()

#---------------------------

# - Affichage des images avec des erreurs
#---corp de la fonction-----
def get_images_with_errors(dataloader, model, nb_error, device):

    # Shuffle du dataloader
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataloader = DataLoader(dataloader.dataset, batch_size=dataloader.batch_size, shuffle=True, collate_fn=dataloader.collate_fn)
        
    pbar = tqdm(dataloader, desc="🔍 Validation", leave=False)
    n_images = 0
    n_succes = 0
    n_error = 0
    errors_images = []
    errors_labels = []
    errors_pred = []
    outputs_err = []
    errors_id = []
    for images, targets in pbar:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(images)

        for i in range(len(images)):
            if outputs[i]["hoi_logits"] is not None:
                hoi_logit = outputs[i]["hoi_logits"]
                if hoi_logit.numel() > 0:
                    hoi_probs = outputs[i]['hoi_probs']
                    main_idx = hoi_probs[:, 1:].max(dim=1).values.argmax()
                    
                    # on verifie que la boxe correspond à celle du label
                    most_likely_boxe = find_matching_pair(outputs[i]['pair_boxes'], targets[i]['boxes'][0], targets[i]['boxes'][1])
                    if (main_idx == most_likely_boxe) and torch.argmax(hoi_probs[main_idx]).item() == targets[i]["hoi_label"].item():  #On vérifie que l'image est bien prédite
                        n_succes += 1
                    else:
                        n_error += 1
                        errors_images.append(images[i])
                        outputs_err.append(outputs[i])
                        if main_idx == most_likely_boxe:
                            errors_labels.append(targets[i]["hoi_label"].item())
                        else:
                            errors_labels.append(0)
                        errors_pred.append(np.argmax(hoi_probs[main_idx].cpu().detach().numpy()))
                        errors_id.append(targets[i]["image_id"])
                        
                    n_images += 1
            if n_error >= nb_error:
                break
        if n_error >= nb_error:
            break
    return errors_images, errors_labels, errors_pred, n_succes, n_images, outputs_err, errors_id

def display_errors(dataloader, model, nb_error=10, device=None):
    """
    Affiche les images avec des erreurs de prédiction
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    errors_images, errors_labels, error_pred, n_succes, n_images, outputs, errors_id = get_images_with_errors(dataloader, model, nb_error, device)

    print(f"Nombre d'images traitées: {n_images}")
    print(f"Nombre de succès: {n_succes}")
    print(f"Nombre d'erreurs: {len(errors_images)}")

    # Affichage des images avec erreurs
    fig, axes = plt.subplots(1, len(errors_images), figsize=(15, 5))
    for ax, img, label, logit in zip(axes, errors_images, errors_labels, error_pred):
        img = img.cpu().permute(1, 2, 0).numpy()  # Convertir en numpy pour l'affichage
        ax.imshow(img)
        ax.set_title(f"Label: {label}, Logit: {logit}")
        ax.axis('off')
    plt.tight_layout()
    plt.show()
    return outputs, errors_id


#---------------------------

# - faire une inférence sur une image (avec une belle présentation des résultats)
#---corp de la fonction-----
def inference_image(image_path, model, device):
    """
    Effectue une inférence sur une image donnée et affiche l'image avec les boxes des deux bjets concernés
    ainsi que le label de l'intéraction.
    Args:
        image (le chemin): L'image sur laquelle effectuer l'inférence.
        model (torch.nn.Module): Le modèle Mask R-CNN pré-entraîné.
        device (torch.device): Le device sur lequel effectuer l'inférence (CPU ou GPU).
    """
    # Charger l'image
    image = Image.open(image_path).convert("RGB")
    transform = T.Compose([
        T.ToTensor()])
    image = transform(image)  # Ajouter une dimension batch
    image = image.to(device)
    outputs = model([image])
    output = outputs[0]  # On prend le premier élément du batch
    # Afficher l'image
    plt.figure(figsize=(10, 10))
    plt.imshow(image.permute(1, 2, 0).cpu().numpy())  # Convertir en numpy pour l'affichage
    ax = plt.gca()
    # Trouver les boites et le label de l'intéraction
    hoi_probs = output['hoi_probs']
    main_idx = hoi_probs[:, 1:].max(dim=1).values.argmax()
    pair_boxes = output['pair_boxes'][main_idx]
    h_box = pair_boxes[:4]  # [x1, y1, x2, y2] pour le humain
    o_box = pair_boxes[4:]  # [x1, y1, x2, y2] pour l'objet
    # resizer les boites pour les dénormaliser
    h_box = h_box.cpu().detach().numpy()
    o_box = o_box.cpu().detach().numpy()
    h_box = [h_box[0] * image.shape[2], h_box[1] * image.shape[1], h_box[2] * image.shape[2], h_box[3] * image.shape[1]]
    o_box = [o_box[0] * image.shape[2], o_box[1] * image.shape[1], o_box[2] * image.shape[2], o_box[3] * image.shape[1]]
    label = torch.argmax(hoi_probs[main_idx]).item()
    # Afficher les boîtes
    ax.add_patch(plt.Rectangle((h_box[0], h_box[1]), h_box[2] - h_box[0], h_box[3] - h_box[1], fill=False, edgecolor='blue', linewidth=2, label='Humain'))
    ax.add_patch(plt.Rectangle((o_box[0], o_box[1]), o_box[2] - o_box[0], o_box[3] - o_box[1], fill=False, edgecolor='red', linewidth=2, label='Objet'))
    # Afficher le label de l'intéraction
    interaction_labels = {0: "Not concerned", 1: "Using", 2: "Passive"}
    interaction_label = interaction_labels.get(label, "Unknown")
    type_objet = "vélo" if output["object_class"].item() == 2 else "skateboard" 
    plt.title(f"Interaction: {interaction_label} avec {type_objet}")
    plt.axis('off')
    plt.legend()
    plt.show()


#---------------------------

# Calcul l'accuracy avec la méthode d'évaluaion stricte
def compute_strict_accuracy(val_loader, model, device):
    """
    Permet de calculer la précision stricte d'un modèle selon un dataloader, renvoie l'accuracy
    """
    num_img = 0

    accuracy = 0
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc="🔍 Validation", leave=False)
        
        for images, targets in pbar:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            outputs = model(images)
            
            
            for i in range(len(images)):
                if outputs[i]["hoi_logits"] is not None:
                    hoi_logit = outputs[i]["hoi_logits"]
                    hoi_labels = create_target(outputs[i], targets[i])
                    main_idx = hoi_logit[:, 1:].max(dim=1).values.argmax()
                    pred = torch.argmax(hoi_logit[main_idx])
                    true_idx = torch.argmax(hoi_labels)
                    label = hoi_labels[true_idx]
                    if main_idx != true_idx or pred != label:
                        accuracy += 0
                    else:
                        accuracy += 1
                    num_img += 1

            pbar.set_postfix({'Accuracy': f'{(accuracy/ num_img):.4f}'})
    
    return (accuracy) / num_img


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

    acc = compute_strict_accuracy(val_loader, model, device)

    # Obtenir les dataloaders filtrés
    bike_loader, skate_loader = get_dataloader_filtered(val_loader)

    # Calculer la matrice de confusion sur le val loader
    # cm = get_matrix_confusion_on_right_pair(skate_loader, model, device)
    # print(cm)

    # Calculer la matrice de confusion pour le vélo
    # cm = bike_cm = get_matrix_confusion(val_loader, model, device)
    # print(cm)
    # Calculer la matrice de confusion pour le vélo
    # bike_cm = get_matrix_confusion(bike_loader, model, device)
    
    # Calculer la matrice de confusion pour le skate
    # skate_cm = get_matrix_confusion(skate_loader, model, device)

    # Afficher les courbes de loss
    # plot_loss_curves_from_csv("../results/training_metrics.csv")

    # Afficher une image
    # inference_image("../data/raw_images/000000006489.jpg", model, device)