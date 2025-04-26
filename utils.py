import os
import shutil
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import cv2
from matplotlib.widgets import Button
import json
import tqdm
import base64
from io import BytesIO
import zlib
import parse
import requests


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
    id_image: 123456,
    nom_image: "image.jpg",
    chemin_image: "raw_images/image.jpg",
    url_coco : "http://images.cocodataset.org/val2017/000000123456.jpg",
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
    label: "using/passif"
    }
    """
    image_info = {
        "id_image": parse.parse("{n}.jpg", os.path.basename(sample.filepath)).named["n"],
        "nom_image": os.path.basename(sample.filepath),
        "chemin_image": sample.filepath,
        "url_coco": f"http://images.cocodataset.org/val2017/{os.path.basename(sample.filepath)}",
        "type_image": type_objet,
        "masques": {}
    }
    
    # Parcourir les détections et remplir le dictionnaire
    image_info["masques"]["person"] = get_masks(sample, "person")
    image_info["masques"][type_objet] = get_masks(sample, type_objet)
    
    return image_info

def save_image_raw_data(sample):
    """
    Enregistre l'image dans le répertoire raw_data.
    
    Args:
        sample: Un échantillon du dataset fiftyone
    
    Returns:
        Le nouveau chemin de l'image enregistrée dans raw_data
    """
    # Créer un dossier pour les images extraites si il n'existe pas
    if not os.path.exists("raw_images"):
        os.makedirs("raw_images", exist_ok=True)

    # Copier l'image dans le dossier de destination
    sample_path = sample.filepath
    image_name = os.path.basename(sample_path)
    destination_path = os.path.join("raw_images", image_name)
    
    if not os.path.exists(destination_path):
        shutil.copy(sample_path, destination_path)
        print(f"Copié: {image_name}")

    return destination_path

def download_raw_images():
    """
    Télécharge les images du dataset depuis le fichier dataset.json.
    Stocke les images dans raw_images.
    """

    os.makedirs("raw_images", exist_ok=True)
    with open('data/dataset.json') as f:
        data = json.load(f)
    for image in data:
        img_from_json = data[image]
        if not os.path.exists(img_from_json["chemin_image"]):
            try:
                response = requests.get(img_from_json["url_coco"])
            except requests.exceptions.RequestException as e:
                raise(e)
            img_data = response.content
            with open(img_from_json["chemin_image"], 'wb') as img:
                img.write(img_data)
                print(f"Downloaded image {img_from_json["nom_image"]} and saved as {img_from_json["chemin_image"]}")
        else:
            print(f"{img_from_json["chemin_image"]} already exists")

def prepare_pour_json(data):
    """
    Convertit les objets non-sérialisables en JSON en types Python natifs.
    Encode les masques booléens de manière optimisée.
    
    Args:
        data: Le dictionnaire à convertir
        
    Returns:
        Un dictionnaire qui peut être sérialisé en JSON
    """
    if isinstance(data, dict):
        result = {}
        for k, v in data.items():
            # Traitement spécial pour les masques
            if k == 'mask' and isinstance(v, np.ndarray) and v.dtype == bool:
                result[k] = encode_binary_mask(v)
                result['_mask_encoding'] = 'compressed'  # Marqueur pour identifier la méthode d'encodage
            else:
                result[k] = prepare_pour_json(v)
        return result
    elif isinstance(data, list):
        return [prepare_pour_json(item) for item in data]
    elif isinstance(data, np.ndarray):
        if data.dtype == bool:
            # Encoder spécifiquement les tableaux booléens
            return {
                '_type': 'binary_mask', 
                'data': encode_binary_mask(data),
                'shape': data.shape
            }
        # Pour les autres types d'arrays
        return data.tolist()
    elif isinstance(data, np.bool_):
        return bool(data)
    elif isinstance(data, (np.int_, np.intc, np.intp, np.int8, np.int16, np.int32, np.int64,
                          np.uint8, np.uint16, np.uint32, np.uint64)):
        return int(data)
    elif isinstance(data, (np.float_, np.float16, np.float32, np.float64)):
        return float(data)
    else:
        return data

def encode_binary_mask(mask):
    """
    Encode un masque binaire (booléen) en utilisant compression zlib et encodage base64.
    Cette méthode est bien plus simple et robuste que le RLE manuel.
    
    Args:
        mask: Un array numpy de booléens
        
    Returns:
        Un dictionnaire contenant les données encodées
    """
    # Convertir en uint8 (0 et 1)
    mask_uint8 = mask.astype(np.uint8)
    
    # Compresser avec zlib
    buffer = BytesIO()
    np.save(buffer, mask_uint8)
    compressed = zlib.compress(buffer.getvalue())
    
    # Encoder en base64
    encoded = base64.b64encode(compressed).decode('ascii')
    
    return {
        'compressed_data': encoded,
        'shape': mask.shape
    }

def decode_binary_mask(encoded_data):
    """
    Décode un masque binaire à partir de sa représentation compressée.
    
    Args:
        encoded_data: Dictionnaire contenant les données encodées et la forme
        
    Returns:
        Un array numpy de booléens reconstituant le masque original
    """
    compressed_data = encoded_data['compressed_data']
    
    # Décoder depuis base64
    decoded_bytes = base64.b64decode(compressed_data)
    
    # Décompresser
    decompressed = zlib.decompress(decoded_bytes)
    
    # Charger l'array
    buffer = BytesIO(decompressed)
    mask_uint8 = np.load(buffer)
    
    # Convertir en booléen
    return mask_uint8.astype(bool)


def reconstituer_masques(data):
    """
    Reconstitue récursivement les masques booléens à partir des données encodées.
    
    Args:
        data: Les données à traiter
        
    Returns:
        Les données avec les masques reconstitués
    """
    if isinstance(data, dict):
        # Cas pour les objets de type masque binaire
        if '_type' in data and data['_type'] == 'binary_mask' and 'data' in data:
            return decode_binary_mask(data['data'])
        
        # Cas pour les masques dans le format spécifique de l'objet
        if 'mask' in data and '_mask_encoding' in data and data['_mask_encoding'] == 'compressed':
            result = {k: reconstituer_masques(v) for k, v in data.items() 
                     if k not in ['_mask_encoding']}
            result['mask'] = decode_binary_mask(result['mask'])
            return result
        
        return {k: reconstituer_masques(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [reconstituer_masques(item) for item in data]
    else:
        return data


def charger_donnees_json(json_path):
    """
    Charge les données JSON et convertit les masques encodés en arrays numpy.
    
    Args:
        json_path: Chemin vers le fichier JSON
        
    Returns:
        Les données avec les masques décodés
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    return reconstituer_masques(data)

def merge_datasets(file1, file2):
    if not os.path.exists(file1) or not os.path.exists(file2):
        print("One of the two files doesn't exist")
    with open(file1, "r") as f1:
        dataset1 = json.load(f1)
    with open(file2, "r") as f2:
        dataset2 = json.load(f2)
    total_dataset = dataset1
    for img in dataset2:
        total_dataset[img] = dataset2[img]
    with open("data/merged_dataset.json", "w") as merged_dataset:
        json.dump(total_dataset, merged_dataset)

# Fonction principale pour sauvegarder les données
def sauvegarder_donnees(resultat_annoter, data, sample_id, json_path):
    """
    Prépare et sauvegarde les données au format JSON.
    
    Args:
        resultat_annoter: Données à sauvegarder
        data: Dictionnaire contenant toutes les données
        sample_id: Identifiant de l'échantillon
        json_path: Chemin du fichier JSON
    """
    # Préparer les données pour la sérialisation JSON
    resultat_json_compatible = prepare_pour_json(resultat_annoter)
    
    # Ajouter au dictionnaire global
    data[sample_id] = resultat_json_compatible
    
    # Sauvegarder
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)
        
    return data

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
        
        # On spécifie qu'on évite person pour pouvoir skip 
        n_masques = len(masques)
        if n_masques == 1 and categorie != "person":
            print(f"Un seul masque disponible pour '{categorie}', sélectionné automatiquement")
            return masques[0]
        
        # Créer une figure pour afficher les masques
        fig, axes = plt.subplots(1, n_masques, figsize=(4*n_masques, 4))
        if n_masques == 1:
            axes = [axes]
        
        fig.suptitle(f"Sélectionnez un masque pour '{categorie}'", fontsize=14)
        
        # Variable pour stocker l'index du masque sélectionné
        selected_idx = [None]
        skip = [False]
        
        # Fonction appelée lors d'un clic sur un masque
        def on_mask_click(event):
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

        def on_skip(event):
            skip[0] = True
            plt.close(fig)
        
        # Afficher chaque masque dans un subplot
        for i, mask_data in enumerate(masques):
            # Récupérer le masque et la bbox
            # print(mask_data)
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
        validate_ax = plt.axes([0.39, 0.05, 0.1, 0.075])
        validate_button = Button(validate_ax, 'Valider')
        validate_button.on_clicked(on_validate)

        # Button de skip

        skip_ax = plt.axes([0.51, 0.05, 0.1, 0.075])
        skip_button = Button(skip_ax, 'Skip')
        skip_button.on_clicked(on_skip)
        
        # Connecter la fonction de clic à la figure
        cid = fig.canvas.mpl_connect('button_press_event', on_mask_click)
        
        plt.tight_layout(rect=[0, 0.1, 1, 0.95])
        plt.show()
        
        print("kip", skip)
        if skip[0]:
            return None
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
    
    if selections["person"] is None or selections[type_objet] is None:
        return None
    # Créer un nouveau dictionnaire avec les masques sélectionnés
    resultat = donnees.copy()
    resultat["masques"] = {}
    
    # Ajouter les masques sélectionnés au résultat
    if selections["person"]:
        resultat["masques"]["person"] = [selections["person"]]
    if selections[type_objet]:
        resultat["masques"][type_objet] = [selections[type_objet]]
    
    # Afficher une prévisualisation du résultat
    visualiser_sample(resultat, type_objet, alpha)
    return resultat

def visualiser_sample(donnees, type_objet, alpha=0.5):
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

def annoter_sample(data, alpha=0.5):
    """
    Affiche une image avec ses masques sélectionnés et permet à l'utilisateur
    d'annoter l'image avec les étiquettes "using" ou "passif".
    
    Args:
        data: Dictionnaire contenant les informations de l'image et les masques sélectionnés
        alpha: La transparence des masques (par défaut: 0.5)
    
    Returns:
        dict: Le dictionnaire d'entrée avec l'annotation ajoutée sous la clé "label"
    """
    
    # Charger l'image originale
    image_path = data["chemin_image"]
    print(f"Chargement de l'image: {image_path}")
    image = np.array(Image.open(image_path))
    height, width = image.shape[:2]
    
    # Créer une copie de l'image pour y superposer tous les masques
    image_with_masks = image.copy()
    
    # Variable pour stocker l'annotation choisie
    annotation = [None]
    
    # Fonction pour appliquer un masque sur l'image
    def apply_mask(image_with_masks, mask_data, color, alpha):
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
        
        # Appliquer une couleur semi-transparente aux zones de masque
        overlay = image_with_masks.copy()
        overlay[full_mask > 0] = color
        result = cv2.addWeighted(overlay, alpha, image_with_masks, 1 - alpha, 0)
        
        # Dessiner le rectangle de la bbox
        cv2.rectangle(result, (x_min, y_min), (x_max, y_max), color, 2)
        
        return result
    
    # Appliquer les masques de personnes (en rouge)
    if "person" in data["masques"] and data["masques"]["person"]:
        for mask_data in data["masques"]["person"]:
            image_with_masks = apply_mask(image_with_masks, mask_data, [255, 0, 0], alpha)  # Rouge pour les personnes
    
    # Appliquer les masques d'objets (en bleu)
    type_objet = data["type_image"]
    if type_objet in data["masques"] and data["masques"][type_objet]:
        for mask_data in data["masques"][type_objet]:
            image_with_masks = apply_mask(image_with_masks, mask_data, [0, 0, 255], alpha)  # Bleu pour les objets
    
    # Créer la figure et les boutons pour l'annotation
    fig, ax = plt.subplots(figsize=(10, 8))
    plt.subplots_adjust(bottom=0.2)
    
    # Fonction pour le bouton "using"
    def on_using(event):
        annotation[0] = "using"
        plt.close(fig)
    
    # Fonction pour le bouton "passif"
    def on_passif(event):
        annotation[0] = "passif"
        plt.close(fig)
    
    # Afficher l'image avec les masques
    ax.imshow(image_with_masks)
    ax.set_title(f"Annotez l'image: {data['nom_image']}")
    ax.axis('off')
    
    # Ajouter une légende pour les couleurs
    ax.text(10, 30, "Personne", color='red', fontsize=12, weight='bold', 
            bbox=dict(facecolor='white', alpha=0.7))
    ax.text(10, 60, f"{type_objet}", color='blue', fontsize=12, weight='bold',
            bbox=dict(facecolor='white', alpha=0.7))
    
    # Ajouter les boutons
    ax_using = plt.axes([0.3, 0.05, 0.15, 0.075])
    ax_passif = plt.axes([0.55, 0.05, 0.15, 0.075])
    
    btn_using = Button(ax_using, 'Using', color='lightgreen')
    btn_passif = Button(ax_passif, 'Passif', color='lightcoral')
    
    btn_using.on_clicked(on_using)
    btn_passif.on_clicked(on_passif)
    
    # Ajouter du texte explicatif
    fig.text(0.5, 0.12, "Choisissez 'Using' si la personne utilise activement l'objet\n"
             "Choisissez 'Passif' si la personne n'interagit pas avec l'objet", 
             ha='center', fontsize=10)
    
    plt.tight_layout(rect=[0, 0.15, 1, 1])
    plt.show()
    
    # Vérifier si une annotation a été choisie
    if annotation[0] is None:
        print("Aucune annotation n'a été sélectionnée. L'image ne sera pas annotée.")
        return data
    
    # Ajouter l'annotation au dictionnaire
    data["label"] = annotation[0]
    print(f"Image annotée comme: {annotation[0]}")
    
    return data

def add_to_skipfile(image_number):
    """
    Ajoute le numéro d'image à un fichier de saut pour éviter de le traiter à nouveau.
    
    Args:
        image_number (str): Numéro de l'image à ajouter
    """
    with open("data/skipfile.txt", "a") as f:
        f.write(f"{image_number}\n")
    # print(f"Image {image_number} ajoutée au fichier de saut.")

def get_skip_list():
    """
    Récupère les numéros d'images à ignorer depuis le fichier de saut.
    
    Returns:
        set: Un ensemble contenant les numéros d'images à ignorer
    """
    if not os.path.exists("data/skipfile.txt"):
        return set()
    
    with open("data/skipfile.txt", "r") as f:
        skip_images = {line.strip() for line in f}
    
    return skip_images

def traiter_et_sauvegarder_dataset(json_path, nb_images, type_objet, dataset):
    """
    Traite un nombre spécifié d'images du dataset, permet la sélection interactive
    des masques et sauvegarde les résultats dans un fichier JSON.
    
    Args:
        json_path (str): Chemin vers le fichier JSON où sauvegarder les résultats
        nb_images (int): Nombre d'images à traiter
        type_objet (str): Type d'objet à traiter (ex: "skateboard")
        dataset: Dataset fiftyone
    
    Returns:
        dict: Dictionnaire contenant toutes les données traitées
    """
    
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
    total_images = len(dataset)
    if nb_images > total_images:
        print(f"Attention: Le dataset ne contient que {total_images} images. "
              f"Traitement limité à {total_images} images.")
        nb_images = total_images
    
    # Filtrer les images qui n'ont pas déjà été traitées
    images_a_traiter = []
    skiplist = get_skip_list()
    for i, sample in enumerate(dataset):
        if i >= nb_images:
            break
        image_number = sample.filepath.split("/")[-1].split(".")[0]
        print("image number : ",image_number)
        
        if image_number not in data and image_number not in skiplist:
            images_a_traiter.append(sample)
    
    print(f"Images à traiter: {len(images_a_traiter)} sur {nb_images} demandées.")
    
    # Traiter chaque image avec une barre de progression
    for sample in tqdm.tqdm(images_a_traiter, desc="Traitement des images"):
        print(f"\nTraitement de l'image: {sample.id}")
        
        # Appeler la fonction de sélection interactive
        # try:
        resultat = selectionner_masques(sample, type_objet)

        if resultat is None:
            print("Image ignorée.")
            image_number = sample.filepath.split("/")[-1].split(".")[0]
            add_to_skipfile(image_number)
            continue
        # Annoter le sample avec l'annotation choisie

        resultat_annoter = annoter_sample(resultat)
        # Ajouter le résultat au dictionnaire avec l'ID de l'image comme clé
        resultat_annoter["chemin_image"] = save_image_raw_data(sample)

        # Sauvegarder après chaque image (pour éviter la perte de données en cas d'erreur)
        # print("dico resultant",resultat_annoter)
        id = resultat_annoter["id_image"]
        data = sauvegarder_donnees(resultat_annoter, data, id, json_path)
        print(f"Image {id} traitée et sauvegardée.")
        # except Exception as e:
        #     print(f"Erreur lors du traitement de l'image {sample.id}: {e}")
            # Continuer avec l'image suivante
    
    print(f"\nTraitement terminé. {len(data)} images au total dans le fichier JSON.")
    return data


