import torch
import torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as T
from torchvision.utils import draw_bounding_boxes, draw_segmentation_masks
import torchinfo

# Fonction pour charger le modèle Mask R-CNN préentraîné
def load_mask_rcnn():
    weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
    model = maskrcnn_resnet50_fpn(weights=weights)
    model.eval()
    return model, weights

# Fonction pour explorer l'architecture du modèle
def explore_model_architecture(model):
    print("Composants principaux du modèle Mask R-CNN:")
    for name, module in model.named_children():
        print(f"- {name}: {type(module).__name__}")
        
    # Exploration du backbone (ResNet50 + FPN)
    print("\nArchitecture du backbone:")
    for name, module in model.backbone.named_children():
        print(f"- {name}: {type(module).__name__}")
    
    # Explorons la RPN (Region Proposal Network)
    print("\nArchitecture du RPN:")
    for name, module in model.rpn.named_children():
        print(f"- {name}: {type(module).__name__}")
    
    # Explorons les têtes du roi
    print("\nArchitecture des têtes ROI:")
    for name, module in model.roi_heads.named_children():
        print(f"- {name}: {type(module).__name__}")
    
    # Résumé détaillé du modèle avec torchinfo
    print("\nRésumé complet du modèle:")
    batch_size = 1
    summary = torchinfo.summary(model, input_size=(batch_size, 3, 224, 224), 
                               verbose=0, col_names=["input_size", "output_size", "num_params", "kernel_size"])
    print(summary)

# Fonction pour visualiser les prédictions
def visualize_predictions(image, outputs, weights):
    # Récupérer les prédictions
    boxes = outputs[0]["boxes"].detach().cpu()
    scores = outputs[0]["scores"].detach().cpu()
    labels = outputs[0]["labels"].detach().cpu()
    masks = outputs[0]["masks"].detach().cpu()
    
    # Filtrer les prédictions avec un score supérieur à un seuil
    score_threshold = 0.7
    high_scores_idxs = torch.where(scores > score_threshold)[0]
    boxes = boxes[high_scores_idxs]
    labels = labels[high_scores_idxs]
    masks = masks[high_scores_idxs]
    
    # Convertir l'image en tensor
    image_tensor = T.ToTensor()(image)
    print("Image convertie en tensor:", image_tensor.shape)
    # Dessiner les boîtes
    if len(boxes) > 0:
        box_image = draw_bounding_boxes(
            image=image_tensor * 255,  # Scale to 0-255
            boxes=boxes,
            labels=[weights.meta["categories"][label.item()] for label in labels],
            colors="red",
            width=2
        )
        print("Boîtes dessinées sur l'image.")
        # Convertir les masques en booléens pour la visualisation
        masks_bool = masks > 0.5
        masks_bool = masks_bool.squeeze(1)
        
        # Dessiner les masques
        if masks_bool.shape[0] > 0:
            mask_image = draw_segmentation_masks(
                image=image_tensor * 255,  # Scale to 0-255
                masks=masks_bool,
                alpha=0.5,
            )
            print("Masques dessinés sur l'image.")
            
            # Afficher les résultats
            fig, ax = plt.subplots(1, 3, figsize=(15, 5))
            ax[0].imshow(image)
            ax[0].set_title("Image originale")
            ax[0].axis("off")
            
            ax[1].imshow(box_image.permute(1, 2, 0).numpy() / 255.0)
            ax[1].set_title("Détections (boîtes)")
            ax[1].axis("off")
            
            # ax[2].imshow(mask_image.permute(1, 2, 0).numpy() / 255.0)
            ax[2].set_title("Segmentation (masques)")
            ax[2].axis("off")
            
            print("Affichage des résultats.")
            plt.tight_layout()
            plt.show()
        else:
            print("Aucun masque détecté avec un score suffisant.")
    else:
        print("Aucune détection avec un score suffisant.")

# Fonction pour analyser les caractéristiques d'entrée/sortie
def analyze_input_output(model):
    print("Analyse des caractéristiques d'entrée/sortie du modèle Mask R-CNN:")
    
    print("\nEntrée:")
    print("- Le modèle accepte des images RGB (3 canaux)")
    print("- Format d'entrée: Tensor de taille [batch_size, 3, height, width]")
    print("- Les valeurs des pixels doivent être normalisées entre 0 et 1")
    
    print("\nSortie:")
    print("- Liste de dictionnaires (un dictionnaire par image dans le batch)")
    print("- Chaque dictionnaire contient:")
    print("  * 'boxes': Coordonnées des boîtes englobantes [x1, y1, x2, y2]")
    print("  * 'labels': Identifiants des classes détectées")
    print("  * 'scores': Scores de confiance pour chaque détection")
    print("  * 'masks': Masques de segmentation binaires pour chaque objet")

# Fonction pour exécuter une inférence et analyser les résultats
def run_inference_and_analyze(model, weights, image_path):
    # Charger et transformer l'image
    image = Image.open(image_path).convert("RGB")
    # image_tensor = torch.tensor(image).unsqueeze(0)  # Ajouter la dimension batch
    transform = T.Compose([T.ToTensor()])
    image_tensor = transform(image).unsqueeze(0)  # Ajouter la dimension batch
    
    # Exécuter l'inférence
    with torch.no_grad():
        outputs = model(image_tensor)
    
    # Informations sur les sorties
    print("\nAnalyse des résultats de l'inférence:")
    print(f"Nombre de détections: {len(outputs[0]['boxes'])}")
    
    # Score moyen des détections
    scores = outputs[0]["scores"]
    print(f"Score moyen: {scores.mean().item():.4f}")
    
    # Classes détectées
    labels = outputs[0]["labels"]
    class_names = [weights.meta["categories"][label.item()] for label in labels]
    unique_classes, counts = np.unique(class_names, return_counts=True)
    print("Classes détectées:")
    for cls, count in zip(unique_classes, counts):
        print(f"  - {cls}: {count} instances")
    
    # Tailles des boîtes
    boxes = outputs[0]["boxes"]
    widths = boxes[:, 2] - boxes[:, 0]
    heights = boxes[:, 3] - boxes[:, 1]
    areas = widths * heights
    print(f"Taille moyenne des boîtes (pixels²): {areas.mean().item():.2f}")
    
    # Visualiser les masques les plus confiants
    visualize_predictions(image, outputs, weights)
    
    return outputs


# Chargement du modèle
model, weights = load_mask_rcnn()
print("Modèle Mask R-CNN chargé avec succès!")

# Explorer l'architecture
explore_model_architecture(model)

# Analyser les caractéristiques d'entrée/sortie
# analyze_input_output(model)

# Exécuter l'inférence sur une image et analyser les résultats
num = "352041"
image_path = f"data/raw_images/000000{num}.jpg"

# results = run_inference_and_analyze(model, weights, image_path)
# print(results)
