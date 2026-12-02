import cv2
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog
from detectron2.utils.file_io import PathManager
import matplotlib.pyplot as plt
import numpy as np
import random
import json
import os
import numpy as np
import base64
import zlib
from datetime import datetime


def visualiser_prediction_panoptique(image, panoptic_seg, segments_info, metadata):
    """
    Visualise les résultats de segmentation panoptique.
    
    Args:
        image: L'image d'origine (format BGR)
        panoptic_seg: Tenseur des segments panoptiques
        segments_info: Informations sur les segments
        metadata: Métadonnées du dataset
    
    Returns:
        Image avec visualisation
    """
    # Convertion de BGR à RGB
    image_rgb = image[:, :, ::-1]
    v = Visualizer(image_rgb, metadata, scale=1.2)
    v_out = v.draw_panoptic_seg_predictions(panoptic_seg.to("cpu"), segments_info)
    return v_out.get_image()[:, :, ::-1]  # Reconvertir en BGR

def extraire_instances_par_categorie(panoptic_seg, segments_info):
    """
    Extrait et organise les instances par catégorie.
    
    Args:
        panoptic_seg: Tenseur des segments panoptiques
        segments_info: Informations sur les segments
    
    Returns:
        Un dictionnaire {category_id: [segment_ids]} et un dictionnaire de statistiques
    """
    categories = {}
    stats = {"total_instances": 0, "stuff": 0, "things": 0}
    
    for segment in segments_info:
        cat_id = segment["category_id"]
        segment_id = segment["id"]
        is_thing = segment["isthing"]

        if cat_id not in categories:
            categories[cat_id] = []
        
        categories[cat_id].append(segment_id)
        stats["total_instances"] += 1
        
        if is_thing:
            stats["things"] += 1
        else:
            stats["stuff"] += 1
    
    return categories, stats

def masque_binaire_par_instance(panoptic_seg, instance_id):
    """
    créer un masque binaire pour une instance donné
    
    Args:
        panoptic_seg: tensor des segments panoptiques
        instance_id: Id de l'instance à isoler
    
    Returns:
        un masque booléen de l'instance 
    """
    panoptic_numpy = panoptic_seg.cpu().numpy()
    mask = (panoptic_numpy == instance_id).astype(np.uint8)
    return mask

def appliquer_masque_sur_image(image, mask, couleur=(0, 255, 0), alpha=0.5):
    """
    applique le masque sur l'image 
    
    Args:
        image: Image d'origine
        mask: Masque binaire
        couleur: Couleur du masque (B,G,R)
        alpha: Niveau de transparence (0-1)
    
    Returns:
        l'image avec le masque appliqué coloré
    """
    mask_colored = np.zeros_like(image)
    mask_colored[mask == 1] = couleur
    
    result = cv2.addWeighted(image, 1, mask_colored, alpha, 0)
    return result

def heatmap_segmentation(panoptic_seg, segments_info):
    """
    crée un heatmap de la seg panoptique
    Args:
        panoptic_seg: output du modèle
        segments_info: info sur les segments sortie également par le modèle
    
    Returns:
       la heatmap
    """
    panoptic_numpy = panoptic_seg.cpu().numpy()
    heatmap = np.zeros((panoptic_numpy.shape[0], panoptic_numpy.shape[1], 3), dtype=np.uint8)
    
    for segment in segments_info:
        category_id = segment["category_id"] 
        random.seed(category_id)
        color = [random.randint(0, 255) for _ in range(3)]
        
        mask = (panoptic_numpy == segment["id"])
        heatmap[mask] = color
    return heatmap

def calculer_statistiques_instances(segments_info, metadata):
    """
    Donne certaines info sur les segments de la seg panoptique.
    
    Args:
        segments_info: Info sur les segments
        metadata: Métadonnées du dataset, nottament les classes
    
    Returns:
        un dictionnaire de statistiques et comptage par catégorie
    """
    stats = {
        "total": len(segments_info),
        "things": 0,
        "stuff": 0,
        "categories": {}
    }
    
    for segment in segments_info:
        cat_id = segment["category_id"]
        is_thing = segment["isthing"]
        
        # on vérifie si c'est un "thing" ou un "stuff" et onprend le nom de catégorie correspondant
        if is_thing:
            if cat_id < len(metadata.thing_classes):
                cat_name = metadata.thing_classes[cat_id]
            else:
                cat_name = f"Unknown-Thing-{cat_id}"
        else:
            # pour les catégories "stuff vérifier que l'index est dans les limites
            stuff_idx = cat_id
            if stuff_idx < len(metadata.stuff_classes):
                cat_name = metadata.stuff_classes[stuff_idx]
            else:
                cat_name = f"Unknown-Stuff-{stuff_idx}"
    
        if cat_name not in stats["categories"]:
            stats["categories"][cat_name] = 0
        
        stats["categories"][cat_name] += 1
        
        if is_thing:
            stats["things"] += 1
        else:
            stats["stuff"] += 1
    return stats

def afficher_tableau_resultats(segments_info, metadata):
    """
    Affiche un tableau formaté avec les résultats de segmentation
    
    Args:
        segments_info: infos sur les segments
        metadata: métadonnées du dataset
    """
    print(f"{'ID':^5} | {'Type':^8} | {'Catégorie':^20} | {'Aire':^10} | {'Score':^6}")
    print("-" * 55)
    
    for segment in segments_info:
        segment_id = segment["id"]
        cat_id = segment["category_id"]
        is_thing = segment["isthing"]
        score = segment.get("score", 0)
        area = segment.get("area", 0)
        
        if is_thing:
            if cat_id < len(metadata.thing_classes):
                cat_name = metadata.thing_classes[cat_id]
            else:
                cat_name = f"Unknown-Thing-{cat_id}"
            seg_type = "Thing"
        else:
            if hasattr(metadata, 'stuff_classes') and cat_id < len(metadata.stuff_classes):
                cat_name = metadata.stuff_classes[cat_id]
            else:
                cat_name = f"Stuff-{cat_id}"
            seg_type = "Stuff"
        
        print(f"{segment_id:^5} | {seg_type:^8} | {cat_name:^20} | {area:^10} | {score:.2f}")

def extraire_objets_specifiques(panoptic_seg, segments_info, metadata, categorie):
    """
    extrait et visualise une catégorie spécifique d'objets.
    
    Args:
        panoptic_seg: tensor des segments panoptiques
        segments_info: informations sur les segments
        metadata: métadonnées du dataset
        categorie: nom de la catégorie à extraire
    
    Returns:
        masque combiné des objets de cette catégorie.
    """
    panoptic_numpy = panoptic_seg.cpu().numpy()
    mask_combined = np.zeros_like(panoptic_numpy, dtype=np.uint8)
    
    # on cherche a trouver l'id de la categorie
    cat_id = None
    if categorie in metadata.thing_classes:
        cat_id = metadata.thing_classes.index(categorie)
        is_thing = True
    elif categorie in metadata.stuff_classes:
        cat_id = metadata.stuff_classes.index(categorie) + len(metadata.thing_classes)
        is_thing = False
    
    if cat_id is None:
        raise ValueError(f"Catégorie '{categorie}' non trouvée dans les métadonnées")
    
    # combiner tous les masques de cette catégorie
    for segment in segments_info:
        if segment["category_id"] == cat_id:
            segment_id = segment["id"]
            mask_combined = np.logical_or(mask_combined, panoptic_numpy == segment_id)
    
    return mask_combined.astype(np.uint8)

def visualiser_prediction_avec_details(image, outputs, metadata):

    """
    Visualise les prédictions avec plusieurs vues détaillées.
    
    Args:
        image: L'Image d'origine
        outputs: sortie du modèle panoptique
        metadata: métadonnées du dataset avec les nom de classes
    
    Returns:
        unen figure matplotlib avec plusieurs sous-figures
    """
    # extraire les données
    panoptic_seg = outputs["panoptic_seg"][0]
    segments_info = outputs["panoptic_seg"][1]
    
    # créer une figure avec plusieurs sous-plots
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    
    # image originale
    axs[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axs[0, 0].set_title("Image Originale")
    axs[0, 0].axis('off')
    
    # Segmentation panoptique
    vis_panoptic = visualiser_prediction_panoptique(image, panoptic_seg, segments_info, metadata)
    axs[0, 1].imshow(cv2.cvtColor(vis_panoptic, cv2.COLOR_BGR2RGB))
    axs[0, 1].set_title("Segmentation Panoptique")
    axs[0, 1].axis('off')
    
    # Carte thermique
    heatmap = heatmap_segmentation(panoptic_seg, segments_info)
    axs[1, 0].imshow(heatmap)
    axs[1, 0].set_title("Carte Thermique des Segments")
    axs[1, 0].axis('off')
    
    # Statistiques
    stats = calculer_statistiques_instances(segments_info, metadata)
    axs[1, 1].axis('off')
    info_text = f"Total segments: {stats['total']}\n"
    info_text += f"Objects (things): {stats['things']}\n"
    info_text += f"Background (stuff): {stats['stuff']}\n\n"
    info_text += "Catégories détectées:\n"
    
    for cat, count in sorted(stats["categories"].items(), key=lambda x: x[1], reverse=True)[:10]:
        info_text += f"- {cat}: {count}\n"
    
    axs[1, 1].text(0.1, 0.5, info_text, fontsize=10, va='center')
    axs[1, 1].set_title("Statistiques")
    
    plt.tight_layout()
    return fig

def extraire_instances_humaines(image, panoptic_seg, segments_info, metadata):
    """
    Extrait toutes les instances de personnes avec des informations supplémentaires.
    Args:
        image: Image d'origine (format BGR)
        panoptic_seg: Tenseur des segments panoptiques
        segments_info: Informations sur les segments
        metadata: Métadonnées du dataset
    
    Returns:
        Liste de dictionnaires contenant les informations pour chaque personne détectée
    """
    panoptic_numpy = panoptic_seg.cpu().numpy()
    
    person_cat_id = None
    for i, class_name in enumerate(metadata.thing_classes):
        if class_name.lower() == "person":
            person_cat_id = i
            break
    
    if person_cat_id is None:
        print("Catégorie 'person' non trouvée dans les métadonnées!")
        return []
    
    road_cat_id = None
    bicycle_cat_id = None
    motorcycle_cat_id = None

    for thing_id, class_name in enumerate(metadata.stuff_classes):
        if "road" in class_name.lower():
            road_cat_id = thing_id
    
    for thing_id, class_name in enumerate(metadata.thing_classes):
        if "bicycle" in class_name.lower():
            bicycle_cat_id = thing_id
        elif "motorcycle" in class_name.lower():
            motorcycle_cat_id = thing_id
    
    # Liste pour stocker les résultats
    human_instances = []
    
    # Rechercher tous les segments de personnes
    for segment in segments_info:
        # Vérifier si c'est une personne
        if segment["isthing"] and segment["category_id"] == person_cat_id:

            segment_id = segment["id"]
            person_mask = (panoptic_numpy == segment_id).astype(np.uint8)
            
            # on dilate légèrement le masque de la personne pour détecter les objets proches
            kernel = np.ones((10, 10), np.uint8)
            dilated_person_mask = cv2.dilate(person_mask, kernel, iterations=2)
            
            # Calculer la boîte englobante
            y_indices, x_indices = np.where(person_mask > 0)
            if len(y_indices) == 0 or len(x_indices) == 0:
                continue  # Ignorer les masques vides
                
            x_min, y_min = np.min(x_indices), np.min(y_indices)
            x_max, y_max = np.max(x_indices), np.max(y_indices)
            bbox = [x_min, y_min, x_max, y_max]  # [x1, y1, x2, y2]
            
            on_road = False
            on_bicycle = False
            on_motorcycle = False
            
            # on cvrifie si la personne est sur la route
            if road_cat_id is not None:
                # Trouver les segments de route
                road_segments = [s["id"] for s in segments_info 
                                if not s["isthing"] and s["category_id"] == road_cat_id]
                
                # Créer un masque combiné pour toutes les routes
                road_mask = np.zeros_like(panoptic_numpy, dtype=bool)
                for road_id in road_segments:
                    road_mask = np.logical_or(road_mask, panoptic_numpy == road_id)
                
                # Calculer l'intersection entre la personne et la route
                intersection = np.logical_and(dilated_person_mask, road_mask).sum()
                if intersection > 0:
                    # Si au moins un certain pourcentage de la personne est sur la route
                    person_area = person_mask.sum()
                    if intersection / person_area > 0.005:  # Seuil arbitraire de 5%
                        on_road = True
            
            # Vérifier si la personne est sur un vélo ou une moto
            # Pour cette vérification, nous allons voir s'il y a un chevauchement significatif
            # entre la personne et un vélo/moto
            if bicycle_cat_id is not None or motorcycle_cat_id is not None:
                for other_segment in segments_info:
                    if not other_segment["isthing"]:
                        continue
                        
                    if (bicycle_cat_id is not None and other_segment["category_id"] == bicycle_cat_id) or \
                       (motorcycle_cat_id is not None and other_segment["category_id"] == motorcycle_cat_id):
                        
                        other_id = other_segment["id"]
                        other_mask = (panoptic_numpy == other_id).astype(np.uint8)
                        
                        # Intersection entre la personne (légèrement dilatée) et l'objet
                        intersection = np.logical_and(dilated_person_mask, other_mask).sum()
                        other_area = other_mask.sum()
                        
                        if intersection > 0 and other_area > 0:
                            # Si l'intersection est significative
                            if intersection / other_area > 0.02:  # Seuil arbitraire de 2%
                                if other_segment["category_id"] == bicycle_cat_id:
                                    on_bicycle = True
                                elif other_segment["category_id"] == motorcycle_cat_id:
                                    on_motorcycle = True
            
            # Créer un dictionnaire avec toutes les informations pour cette personne
            person_info = {
                "id": segment_id,
                "mask": person_mask,
                "bbox": bbox,
                "confidence": segment.get("score", 0),
                "area": person_mask.sum(),
                "on_road": on_road,
                "on_bicycle": on_bicycle,
                "on_motorcycle": on_motorcycle
            }
            
            human_instances.append(person_info)
    
    return human_instances

def visualiser_instances_humaines(image, human_instances):
    """
    Visualise les personnes détectées avec leurs informations.
    
    Args:
        image: Image d'origine
        human_instances: Liste des informations sur les personnes détectées
    
    Returns:
        Image avec annotations
    """
    # Copier l'image pour ne pas modifier l'originale
    vis_image = image.copy()
    
    for idx, person in enumerate(human_instances):
        # Extraire les coordonnées de la boîte englobante
        x1, y1, x2, y2 = person["bbox"]
        
        # Déterminer la couleur en fonction des attributs
        color = (0, 255, 0)  # Vert par défaut
        if person["on_road"]:
            color = (0, 0, 255)  # Rouge pour les personnes sur la route
        if person["on_bicycle"]:
            color = (255, 0, 0)  # Bleu pour les personnes sur un vélo
        if person["on_motorcycle"]:
            color = (255, 0, 255)  # Magenta pour les personnes sur une moto
        
        # Dessiner la boîte englobante
        cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)
        
        # Créer l'étiquette
        label = f"Person {idx+1}"
        attributes = []
        if person["on_road"]:
            attributes.append("on road")
        if person["on_bicycle"]:
            attributes.append("on bicycle")
        if person["on_motorcycle"]:
            attributes.append("on motorcycle")
        
        if attributes:
            label += ": " + ", ".join(attributes)
        
        # Dessiner l'étiquette avec un fond
        text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        cv2.rectangle(vis_image, (x1, y1 - text_size[1] - 4), (x1 + text_size[0], y1), color, -1)
        cv2.putText(vis_image, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Optionnel: afficher le masque avec une couleur semi-transparente
        mask_color = (*color, 128)  # Ajouter canal alpha
        mask_overlay = np.zeros_like(vis_image)
        mask_overlay[person["mask"] > 0] = mask_color[:3]
        vis_image = cv2.addWeighted(vis_image, 1.0, mask_overlay, 0.5, 0)
    
    # Ajouter une légende
    legends = [
        ("Person", (0, 255, 0)),
        ("On Road", (0, 0, 255)),
        ("On Bicycle", (255, 0, 0)),
        ("On Motorcycle", (255, 0, 255))
    ]
    
    y_offset = 20
    for text, color in legends:
        cv2.putText(vis_image, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        y_offset += 20
    
    return vis_image

def generer_resume_humains(human_instances):
    """
    Génère un résumé textuel des personnes détectées.
    
    Args:
        human_instances: Liste des informations sur les personnes détectées
    
    Returns:
        Chaîne de caractères avec le résumé
    """
    resume = ""
    if len(human_instances) != 0:

        resume = f"Total de personnes détectées: {len(human_instances)}\n\n"
        
        stats = {
            "total": len(human_instances),
            "on_road": sum(1 for p in human_instances if p["on_road"]),
            "on_bicycle": sum(1 for p in human_instances if p["on_bicycle"]),
            "on_motorcycle": sum(1 for p in human_instances if p["on_motorcycle"])
        }
        
        resume += f"- Personnes sur la route: {stats['on_road']} ({stats['on_road']/stats['total']*100:.1f}%)\n"
        resume += f"- Personnes sur un vélo: {stats['on_bicycle']} ({stats['on_bicycle']/stats['total']*100:.1f}%)\n"
        resume += f"- Personnes sur une moto: {stats['on_motorcycle']} ({stats['on_motorcycle']/stats['total']*100:.1f}%)\n\n"
        
        resume += "Détails par personne:\n"
        for idx, person in enumerate(human_instances):
            resume += f"Personne {idx+1}:\n"
            resume += f"  - Confiance: {person['confidence']:.2f}\n"
            resume += f"  - Surface (pixels): {person['area']}\n"
            resume += f"  - Position: x=[{person['bbox'][0]}-{person['bbox'][2]}], y=[{person['bbox'][1]}-{person['bbox'][3]}]\n"
            
            attributes = []
            if person["on_road"]:
                attributes.append("sur la route")
            if person["on_bicycle"]:
                attributes.append("sur un vélo")
            if person["on_motorcycle"]:
                attributes.append("sur une moto")
            
            if attributes:
                resume += f"  - Attributs: {', '.join(attributes)}\n"
            else:
                resume += "  - Aucun attribut spécial\n"
            
            resume += "\n"
        
    return resume

def extraire_info_liste_label(image, outputs, metadata, liste_labels):
    """
    Extrait toutes les infos nécéssaire des instances correspondantes au lables.
    
    Args:
        image: Image d'origine (format BGR)
        panoptic_seg: Tenseur des segments panoptiques
        segments_info: Informations sur les segments
        metadata: Métadonnées du dataset
        liste_labels: Liste des labels à extraire
    
    Returns:
        Liste de dictionnaires contenant les informations pour chaque personne détectée
    """
    panoptic_seg = outputs["panoptic_seg"][0]
    segments_info = outputs["panoptic_seg"][1]
    instances = outputs["instances"]

    # Convertir le tenseur en numpy array
    panoptic_numpy = panoptic_seg.cpu().numpy()
    
    # Trouver l'ID de la catégorie "person"
    cat_ids = []
    cat_names_id = {}
    for i, class_name in enumerate(metadata.thing_classes):
        if class_name.lower() in liste_labels:
            cat_names_id[str(i)] = class_name
            cat_ids.append(i)
    
    if len(cat_ids) == 0:
        print("aucune des catégories n'a été trouvé dans les métadonnées!")
        return []
    
    # Liste pour stocker les résultats
    instances_extraite = []
    
    # Rechercher tous les segments de personnes
    for segment in segments_info:
        # Vérifier si le segments fait partie des segments à extraire
        if segment["category_id"] in cat_ids:

            segment_id = segment["id"]

            # Créer le masque binaire pour cette instance
            instance_mask = (panoptic_numpy == segment_id).astype(np.uint8)
            bbox = instances.pred_boxes[segment_id].tensor.cpu().numpy()
            
            # Créer un dictionnaire avec toutes les informations pour cette personne
            instance_info = {
                "id": segment_id,
                "mask": instance_mask,
                "bbox": bbox,
                "confidence": segment.get("score", 0),
                "cat_name" : cat_names_id[segment_id],
            }

            instances_extraite.append(instance_info)
    
    return instances_extraite

def encode_mask(mask: np.ndarray) -> str:
    """
    Compresse un masque booléen en zlib + base64.
    """
    mask_bytes = zlib.compress(mask.astype(np.uint8).tobytes())
    return base64.b64encode(mask_bytes).decode("utf-8")

def convert_obj(obj):
    """
    Convertit les objets pour être compatible en json (notamment les ndarray)
    """
    if isinstance(obj, np.ndarray):
        if obj.dtype == bool or obj.dtype == np.uint8:
            return encode_mask(obj)
        return obj.tolist()
    if isinstance(obj, np.generic): 
        return obj.item()
    raise TypeError(f"L'objet suivant :  {obj.__class__.__name__} n'a pas réussi à être converti en JSON")

def export_data_to_json(data, dossier_sortie="json_outputs", nom_fichier=None):
    """
    Exporte une structure de donnée contenant potentiellement des masques,
    en encodant les masques pour réduire la taille du fichier.
    
    data: les données (contenant potentiellement des masques)
    dossier_sortie: Dossier de destination du json
    nom_fichier: Nom du fichier (sans extension) par default, un timestamp
    """
    os.makedirs(dossier_sortie, exist_ok=True)

    if nom_fichier is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        nom_fichier = f"export_{timestamp}.json"
    elif not nom_fichier.endswith(".json"):
        nom_fichier += ".json"

    chemin_complet = os.path.join(dossier_sortie, nom_fichier)

    with open(chemin_complet, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False, default=convert_obj)

    print(f"Fichier JSON exporté avec succès dans : {chemin_complet}")

def decode_mask(encoded_str: str, shape) -> np.ndarray:
    """
    décode le masque compressé zlib + base64.
    """
    decompressed = zlib.decompress(base64.b64decode(encoded_str))
    return np.frombuffer(decompressed, dtype=np.uint8).reshape(shape).astype(bool)