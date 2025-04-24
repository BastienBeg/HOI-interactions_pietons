import fiftyone as fo
import fiftyone.zoo as foz
import os
import shutil
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import cv2
from matplotlib.widgets import Button

# Télécharger COCO dataset
dataset = foz.load_zoo_dataset(
    "coco-2017",
    split="validation",
    label_types=["segmentations"],  # <= obligatoire
    classes=["person", "skateboard"],
    max_samples=9,  # pour tester
    shuffle=True
)

def get_masks(sample, type_object):
    """
    # Prendre un sample et renvoyer les masques pour un type d'objet donné
    """
    masks = []
    
    # Parcourir les détections et remplir la liste des masques
    for detection in sample.ground_truth.detections:
        if detection.label == type_object:

            masks.append({"mask" :detection.mask, "bbox" : detection.bounding_box  })
    
    return masks

def get_image_info(sample, type_objet):
    """
    # prendre un sample et enregistrer ses masques dans un dictionnaire
    {
    nom_image: "image.jpg",
    chemin_image: "raw_images/image.jpg",
    type_image: "bicycle/skateboard",
    masques: {
        "person": [
            {"mask" : mask 1, "bbox" : [x1, y1, w1, h1] }, 
            {"mask" : mask 2, "bbox" : [x2, y2, w2, h2] },...
        ],
        "agent": [
            {"mask" : mask 1, "bbox" : [x1, y1, w1, h1] }, 
            {"mask" : mask 2, "bbox" : [x2, y2, w2, h2] },...
        ]
    }
    }
    """
    image_info = {
        "nom_image": sample.id,
        "chemin_image": sample.filepath,
        "type_image": type_objet,
        "masques": {}
    }
    
    # Parcourir les détections et remplir le dictionnaire
    image_info["masques"]["person"] = get_masks(sample, "person")
    image_info["masques"][type_objet] = get_masks(sample, type_objet)
    
    return image_info



# Créer un dossier pour les images extraites
os.makedirs("raw_images", exist_ok=True)

# Parcourir toutes les images et filtrer manuellement
for sample in dataset:
    # print(sample)
    # for detection in sample.ground_truth.detections:
    #     print(detection)
    # Copier l'image dans le dossier de destination
    sample_path = sample.filepath
    image_name = os.path.basename(sample_path)
    destination_path = os.path.join("raw_images", image_name)

info1 = get_image_info(dataset.first(), "skateboard")
# dataset.first()

def selectionner_masques(sample, type_objet, alpha=0.7):
    """
    Permet de sélectionner interactivement un masque de personne et un masque d'objet.
    
    Args:
        sample: Un échantillon du dataset fiftyone
        type_objet: Le type d'objet à visualiser (ex: "skateboard")
        alpha: La transparence des masques
    
    Returns:
        Un dictionnaire contenant les informations de l'image avec uniquement 
        les masques sélectionnés.
    """
    # Récupérer les informations de l'image
    donnees = get_image_info(sample, type_objet)
    
    # Charger l'image originale
    image_path = donnees["chemin_image"]
    image = np.array(Image.open(image_path))
    height, width = image.shape[:2]
    
    # Créer un dictionnaire pour stocker les sélections
    selections = {
        "person": None,
        type_objet: None
    }
    
    # Fonction pour visualiser et sélectionner un masque
    def afficher_et_choisir(masques, categorie):
        if not masques:
            print(f"Aucun masque disponible pour '{categorie}'")
            return None
        
        n_masques = len(masques)
        if n_masques == 1:
            print(f"Un seul masque disponible pour '{categorie}', sélectionné automatiquement")
            return masques[0]
        
        # Créer une figure pour afficher les masques
        fig, axes = plt.subplots(1, n_masques, figsize=(4*n_masques, 4))
        if n_masques == 1:
            axes = [axes]
        
        fig.suptitle(f"Sélectionnez un masque pour '{categorie}'", fontsize=14)
        
        # Variable pour stocker l'index du masque sélectionné
        selected_idx = [None]
        
        # Fonction appelée lors d'un clic sur un masque
        def on_click(event):
            for i, ax in enumerate(axes):
                if ax == event.inaxes:
                    selected_idx[0] = i
                    for j, a in enumerate(axes):
                        for spine in a.spines.values():
                            spine.set_edgecolor('red' if j == i else 'black')
                            spine.set_linewidth(3 if j == i else 1)
                    fig.canvas.draw()
                    break
        
        # Fonction pour valider la sélection
        def on_validate(event):
            plt.close(fig)
        
        # Afficher chaque masque dans un subplot
        for i, mask_data in enumerate(masques):
            # Récupérer le masque et la bbox
            print(mask_data)
            mask = mask_data["mask"]
            bbox = mask_data["bbox"]
            
            # Extraire les coordonnées de la bbox
            x, y, w, h = bbox
            
            # Convertir les coordonnées normalisées en coordonnées d'image
            x_min = int(x * width)
            y_min = int(y * height)
            x_max = int((x + w) * width)
            y_max = int((y + h) * height)
            
            # Redimensionner le masque à la taille de la bbox
            mask_resized = cv2.resize(mask.astype(np.uint8), (x_max - x_min, y_max - y_min))
            
            # Créer un masque vide de la taille de l'image
            full_mask = np.zeros((height, width), dtype=np.uint8)
            
            # Placer le masque redimensionné dans le masque complet
            # S'assurer que nous ne dépassons pas les limites de l'image
            y_max = min(y_max, height)
            x_max = min(x_max, width)
            mask_height, mask_width = mask_resized.shape[:2]
            mask_height = min(mask_height, y_max - y_min)
            mask_width = min(mask_width, x_max - x_min)
            
            full_mask[y_min:y_min+mask_height, x_min:x_min+mask_width] = mask_resized[:mask_height, :mask_width]
            
            # Créer une copie de l'image pour y superposer le masque
            overlay_image = image.copy()
            color = [255, 0, 0] if categorie == "person" else [0, 0, 255]
            overlay_image[full_mask > 0] = color
            masked_image = cv2.addWeighted(overlay_image, alpha, image, 1 - alpha, 0)
            
            # Dessiner la bbox
            cv2.rectangle(masked_image, (x_min, y_min), (x_max, y_max), color, 2)
            
            # Afficher l'image avec le masque
            axes[i].imshow(masked_image)
            axes[i].set_title(f"Masque {i+1}")
            axes[i].axis('off')
        
        # Ajouter un bouton de validation
        plt.subplots_adjust(bottom=0.2)
        validate_ax = plt.axes([0.45, 0.05, 0.1, 0.075])
        validate_button = Button(validate_ax, 'Valider')
        validate_button.on_clicked(on_validate)
        
        # Connecter la fonction de clic à la figure
        cid = fig.canvas.mpl_connect('button_press_event', on_click)
        
        plt.tight_layout(rect=[0, 0.1, 1, 0.95])
        plt.show()
        
        # Retourner le masque sélectionné ou le premier par défaut
        if selected_idx[0] is not None:
            return masques[selected_idx[0]]
        return masques[0]  # Sélection par défaut si aucune sélection n'a été faite
    
    # Sélectionner un masque de personne
    if "person" in donnees["masques"] and donnees["masques"]["person"]:
        person_mask = afficher_et_choisir(donnees["masques"]["person"], "person")
        selections["person"] = person_mask
    
    # Sélectionner un masque d'objet
    if type_objet in donnees["masques"] and donnees["masques"][type_objet]:
        object_mask = afficher_et_choisir(donnees["masques"][type_objet], type_objet)
        selections[type_objet] = object_mask
    
    # Créer un nouveau dictionnaire avec les masques sélectionnés
    resultat = {
        "nom_image": donnees["nom_image"],
        "chemin_image": donnees["chemin_image"],
        "type_image": donnees["type_image"],
        "masques": {}
    }
    
    # Ajouter les masques sélectionnés au résultat
    if selections["person"]:
        resultat["masques"]["person"] = [selections["person"]]
    if selections[type_objet]:
        resultat["masques"][type_objet] = [selections[type_objet]]
    
    # Afficher une prévisualisation du résultat
    afficher_resultat(resultat, type_objet, alpha)
    
    return resultat

def afficher_resultat(donnees, type_objet, alpha=0.5):
    """
    Affiche le résultat de la sélection des masques.
    
    Args:
        donnees: Dictionnaire contenant les informations de l'image et les masques sélectionnés
        type_objet: Le type d'objet (ex: "skateboard")
        alpha: La transparence des masques
    """
    # Charger l'image originale
    image_path = donnees["chemin_image"]
    image = np.array(Image.open(image_path))
    height, width = image.shape[:2]
    
    # Créer une copie de l'image pour y superposer tous les masques
    image_with_masks = image.copy()
    
    # Appliquer les masques de personnes (en rouge)
    if "person" in donnees["masques"] and donnees["masques"]["person"]:
        mask_data = donnees["masques"]["person"][0]
        # Récupérer le masque et la bbox
        mask = mask_data["mask"]
        bbox = mask_data["bbox"]
        
        # Extraire les coordonnées de la bbox
        x, y, w, h = bbox
        
        # Convertir les coordonnées normalisées en coordonnées d'image
        x_min = int(x * width)
        y_min = int(y * height)
        x_max = int((x + w) * width)
        y_max = int((y + h) * height)
        
        # Redimensionner le masque à la taille de la bbox
        mask_resized = cv2.resize(mask.astype(np.uint8), (x_max - x_min, y_max - y_min))
        
        # Créer un masque vide de la taille de l'image
        full_mask = np.zeros((height, width), dtype=np.uint8)
        
        # Placer le masque redimensionné dans le masque complet
        # S'assurer que nous ne dépassons pas les limites de l'image
        y_max = min(y_max, height)
        x_max = min(x_max, width)
        mask_height, mask_width = mask_resized.shape[:2]
        mask_height = min(mask_height, y_max - y_min)
        mask_width = min(mask_width, x_max - x_min)
        
        full_mask[y_min:y_min+mask_height, x_min:x_min+mask_width] = mask_resized[:mask_height, :mask_width]
        
        # Appliquer une couleur rouge semi-transparente aux zones de masque
        overlay = image_with_masks.copy()
        overlay[full_mask > 0] = [255, 0, 0]  # Rouge pour les personnes
        image_with_masks = cv2.addWeighted(overlay, alpha, image_with_masks, 1 - alpha, 0)
        
        # Dessiner le rectangle de la bbox
        cv2.rectangle(image_with_masks, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)
    
    # Appliquer les masques d'objets (en bleu)
    if type_objet in donnees["masques"] and donnees["masques"][type_objet]:
        mask_data = donnees["masques"][type_objet][0]
        # Récupérer le masque et la bbox
        mask = mask_data["mask"]
        bbox = mask_data["bbox"]
        
        # Extraire les coordonnées de la bbox
        x, y, w, h = bbox
        
        # Convertir les coordonnées normalisées en coordonnées d'image
        x_min = int(x * width)
        y_min = int(y * height)
        x_max = int((x + w) * width)
        y_max = int((y + h) * height)
        
        # Redimensionner le masque à la taille de la bbox
        mask_resized = cv2.resize(mask.astype(np.uint8), (x_max - x_min, y_max - y_min))
        
        # Créer un masque vide de la taille de l'image
        full_mask = np.zeros((height, width), dtype=np.uint8)
        
        # Placer le masque redimensionné dans le masque complet
        # S'assurer que nous ne dépassons pas les limites de l'image
        y_max = min(y_max, height)
        x_max = min(x_max, width)
        mask_height, mask_width = mask_resized.shape[:2]
        mask_height = min(mask_height, y_max - y_min)
        mask_width = min(mask_width, x_max - x_min)
        
        full_mask[y_min:y_min+mask_height, x_min:x_min+mask_width] = mask_resized[:mask_height, :mask_width]
        
        # Appliquer une couleur bleue semi-transparente aux zones de masque
        overlay = image_with_masks.copy()
        overlay[full_mask > 0] = [0, 0, 255]  # Bleu pour les objets
        image_with_masks = cv2.addWeighted(overlay, alpha, image_with_masks, 1 - alpha, 0)
        
        # Dessiner le rectangle de la bbox
        cv2.rectangle(image_with_masks, (x_min, y_min), (x_max, y_max), (0, 0, 255), 2)
    
    # Afficher l'image avec les masques sélectionnés
    plt.figure(figsize=(10, 8))
    plt.imshow(image_with_masks)
    plt.title("Masques sélectionnés")
    plt.axis('off')
    plt.tight_layout()
    plt.show()

# Exemple d'utilisation
# donnees_selectionnees = selectionner_masques(dataset.first(), "skateboard")
# print(donnees_selectionnees)

import json
import os
import tqdm

def traiter_et_sauvegarder_dataset(json_path, nb_images, type_objet, dataset=None):
    """
    Traite un nombre spécifié d'images du dataset, permet la sélection interactive
    des masques et sauvegarde les résultats dans un fichier JSON.
    
    Args:
        json_path (str): Chemin vers le fichier JSON où sauvegarder les résultats
        nb_images (int): Nombre d'images à traiter
        type_objet (str): Type d'objet à traiter (ex: "skateboard")
        dataset: Dataset fiftyone (si None, utilisera le dataset global)
    
    Returns:
        dict: Dictionnaire contenant toutes les données traitées
    """
    # Utiliser le dataset global si aucun n'est fourni
    if dataset is None:
        # S'assurer que la variable dataset est disponible dans l'espace global
        try:
            dataset
        except NameError:
            print("Erreur : Aucun dataset n'est disponible. Veuillez charger un dataset d'abord.")
            return None
    
    # Charger le JSON existant ou créer un nouveau dictionnaire
    data = {}
    if os.path.exists(json_path):
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            print(f"Fichier JSON existant chargé: {len(data)} images déjà traitées.")
        except json.JSONDecodeError:
            print("Le fichier JSON existe mais est vide ou mal formé. Création d'un nouveau dictionnaire.")
    else:
        print(f"Création d'un nouveau fichier JSON: {json_path}")
        # Créer le répertoire parent si nécessaire
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
    
    # Vérifier que nous n'avons pas dépassé le nombre d'images disponibles
    # total_images = len(dataset)
    # if nb_images > total_images:
    #     print(f"Attention: Le dataset ne contient que {total_images} images. "
    #           f"Traitement limité à {total_images} images.")
    #     nb_images = total_images
    
    # Filtrer les images qui n'ont pas déjà été traitées
    images_a_traiter = []
    i = 0
    for sample in dataset:
        if i >= nb_images:
            break
        if sample.id not in data:
            images_a_traiter.append(sample)
        i += 1
    
    print(f"Images à traiter: {len(images_a_traiter)} sur {nb_images} demandées.")
    
    # Traiter chaque image avec une barre de progression
    for sample in tqdm.tqdm(images_a_traiter, desc="Traitement des images"):
        print(f"\nTraitement de l'image: {sample.id}")
        
        # Appeler la fonction de sélection interactive
        try:
            resultat = selectionner_masques(sample, type_objet)
            
            # Ajouter le résultat au dictionnaire avec l'ID de l'image comme clé
            data[sample.id] = resultat
            
            # Sauvegarder après chaque image (pour éviter la perte de données en cas d'erreur)
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2)
            
            print(f"Image {sample.id} traitée et sauvegardée.")
        except Exception as e:
            print(f"Erreur lors du traitement de l'image {sample.id}: {e}")
            # Continuer avec l'image suivante
    
    print(f"\nTraitement terminé. {len(data)} images au total dans le fichier JSON.")
    return data

def charger_donnees_json(json_path):
    """
    Charge les données d'un fichier JSON.
    
    Args:
        json_path (str): Chemin vers le fichier JSON
    
    Returns:
        dict: Dictionnaire contenant les données
    """
    if os.path.exists(json_path):
        with open(json_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    else:
        print(f"Le fichier {json_path} n'existe pas.")
        return {}

# Exemple d'utilisation
json_path = "data/dataset.json"
donnees = traiter_et_sauvegarder_dataset(json_path, 5, "skateboard", dataset)

# Pour reprendre un traitement interrompu plus tard
# donnees = traiter_et_sauvegarder_dataset(json_path, 10, "skateboard")  # Traitera 5 images supplémentaires

# Pour charger les données sans traitement
# donnees = charger_donnees_json(json_path)