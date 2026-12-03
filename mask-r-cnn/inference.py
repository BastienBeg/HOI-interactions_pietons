"""
Inférence et affichage : charge Mask R-CNN + la tête HOI entraînée, prédit les paires
(personne, objet) d'une image et dessine la paire principale avec son interaction.
Utilisé par demo.py (ligne de commande) et app.py (interface Gradio).
"""
import os

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image, ImageDraw, ImageFont

from mask_rcnn import HOI_CLASSES, MaskRCNNWithHOI

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_WEIGHTS = os.path.join(REPO_ROOT, "model", "hoi_head.pth")
OBJECT_NAMES = {2: "vélo", 41: "skateboard"}

PERSON_COLOR = (31, 119, 180)
OBJECT_COLOR = (255, 127, 14)
OTHER_COLOR = (170, 170, 170)


def load_model(weights=DEFAULT_WEIGHTS, device=None):
    """Mask R-CNN pré-entraîné COCO (téléchargé par torchvision) + poids de la tête HOI."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = MaskRCNNWithHOI()
    model.hoi_head.load_state_dict(torch.load(weights, map_location="cpu"))
    return model.to(device).eval()


@torch.no_grad()
def predict(model, image: Image.Image):
    """
    Renvoie un dict :
        'pairs' : liste de paires triées par score d'interaction décroissant, chacune avec
                  'person_box', 'object_box' (pixels), 'object', 'probs' (not concerned, using, passif),
                  'label', 'person_det', 'object_det' (indices dans les détections)
        'detections' : sortie de Mask R-CNN (boîtes, labels, scores, masques)
        'others' : boîtes des personnes / objets détectés (score > seuil)
    """
    device = next(model.parameters()).device
    tensor = TF.to_tensor(image.convert("RGB")).to(device)
    feats = model.extract_features([tensor])[0]
    det = {k: v.cpu() for k, v in feats['detections'].items()}
    w, h = image.size
    scale = torch.tensor([w, h, w, h])

    result = {'detections': det, 'pairs': [],
              'others': [b for b in torch.cat([feats['h_boxes'], feats['o_boxes']]).cpu() * scale]}
    hoi = model.predict_pairs(feats['h_feats'], feats['o_feats'], feats['h_boxes'],
                              feats['o_boxes'], feats['o_labels'])
    if hoi is None:
        return result

    n_o = len(feats['o_boxes'])
    probs = hoi['hoi_probs'].cpu()
    for k in range(len(probs)):
        result['pairs'].append({
            'person_box': (hoi['pair_boxes'][k, :4].cpu() * scale).tolist(),
            'object_box': (hoi['pair_boxes'][k, 4:].cpu() * scale).tolist(),
            'object': OBJECT_NAMES[hoi['pair_object_labels'][k].item()],
            'probs': probs[k].tolist(),
            'label': HOI_CLASSES[probs[k].argmax().item()],
            'person_det': feats['h_det_idx'][k // n_o].item(),
            'object_det': feats['o_det_idx'][k % n_o].item(),
        })
    # même critère que l'évaluation (méthode TP) : paire principale = max des probas using / passif
    result['pairs'].sort(key=lambda p: max(p['probs'][1:]), reverse=True)
    return result


def describe(result):
    """Phrase courte décrivant la paire principale."""
    if not result['pairs']:
        return "aucune paire personne / vélo ou skateboard"
    p = result['pairs'][0]
    if p['label'] == "not concerned":
        return f"pas d'interaction ({max(p['probs'][1:]):.0%} using/passif)"
    return f"{p['label']} — {p['object']} ({max(p['probs']):.0%})"


def _font(size):
    # DejaVu Sans est fournie avec matplotlib (déjà en dépendance) et gère les accents
    try:
        from matplotlib import font_manager
        return ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), size)
    except Exception:
        return ImageFont.load_default()


def draw(image: Image.Image, result, show_masks=True):
    """Dessine les détections secondaires en gris, et la paire principale en couleur avec son label."""
    img = image.convert("RGB").copy()
    w, h = img.size
    lw = max(2, round(min(w, h) / 200))
    font = _font(max(14, round(min(w, h) / 28)))

    pair = result['pairs'][0] if result['pairs'] else None
    if pair and show_masks and 'masks' in result['detections']:
        overlay = np.array(img, dtype=np.float32)
        for idx, color in ((pair['person_det'], PERSON_COLOR), (pair['object_det'], OBJECT_COLOR)):
            mask = result['detections']['masks'][idx, 0].numpy() > 0.5
            overlay[mask] = 0.55 * overlay[mask] + 0.45 * np.array(color)
        img = Image.fromarray(overlay.astype(np.uint8))

    d = ImageDraw.Draw(img)
    main_boxes = [pair['person_box'], pair['object_box']] if pair else []
    for box in result['others']:
        if not any(np.allclose(box.tolist(), m, atol=1) for m in main_boxes):
            d.rectangle(box.tolist(), outline=OTHER_COLOR, width=max(1, lw // 2))
    if not pair:
        return img

    d.rectangle(pair['person_box'], outline=PERSON_COLOR, width=lw)
    d.rectangle(pair['object_box'], outline=OBJECT_COLOR, width=lw)
    centers = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in main_boxes]
    d.line(centers, fill=(255, 255, 255), width=lw)
    for c in centers:
        d.ellipse([c[0] - 2 * lw, c[1] - 2 * lw, c[0] + 2 * lw, c[1] + 2 * lw], fill=(255, 255, 255))

    text = describe(result)
    x, y = 0, 0
    tw, th = d.textbbox((0, 0), text, font=font)[2:]
    pad = lw * 2
    d.rectangle([x, y, x + tw + 2 * pad, y + th + 2 * pad], fill=(0, 0, 0))
    d.text((x + pad, y + pad), text, fill=(255, 255, 255), font=font)
    return img
