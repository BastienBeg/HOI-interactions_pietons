"""
Inférence et affichage : charge Mask R-CNN (+ Keypoint R-CNN selon la tête) et la tête HOI entraînée, prédit
toutes les relations (personne, objet) d'une image et les dessine.
Utilisé par demo.py (ligne de commande) et app.py (interface Gradio).

La configuration de la tête (branches masques / pose, seuils de taille...) est lue dans le fichier JSON
enregistré à côté des poids (model/hoi_head_v2.json). Sans ce fichier, les poids sont ceux de la version 1
(tête de base, sans seuil de taille).
"""
import json
import os

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image, ImageDraw, ImageFont
from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights, keypointrcnn_resnet50_fpn

from hoi_head import HOIHead
from mask_rcnn import HOI_CLASSES, MaskRCNNWithHOI, match_keypoints
from pair_utils import pair_nms, too_small

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS_V1 = os.path.join(REPO_ROOT, "model", "hoi_head.pth")
WEIGHTS_V2 = os.path.join(REPO_ROOT, "model", "hoi_head_v2.pth")
DEFAULT_WEIGHTS = WEIGHTS_V2 if os.path.exists(WEIGHTS_V2) else WEIGHTS_V1
OBJECT_NAMES = {2: "vélo", 41: "skateboard"}
V1_CONFIG = {"dropout": 0.0, "use_union": False, "use_masks": False, "use_pose": False,
             "min_person_px": 0, "min_object_px": 0, "score_thresh": 0.5}

GREY = (170, 170, 170)
# une couleur par relation (palette lisible sur fond clair et sombre)
RELATION_COLORS = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40),
                   (148, 103, 189), (23, 190, 207), (227, 119, 194), (188, 189, 34)]
MAX_DRAWN = 8


def load_model(weights=DEFAULT_WEIGHTS, device=None):
    """
    Mask R-CNN pré-entraîné COCO (téléchargé par torchvision) + tête HOI. Si la tête utilise la pose,
    Keypoint R-CNN (pré-entraîné COCO, ~230 Mo au premier lancement) est chargé aussi.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    config_path = os.path.splitext(weights)[0] + ".json"
    config = dict(V1_CONFIG)
    if os.path.exists(config_path):
        with open(config_path) as f:
            config.update(json.load(f))
    model = MaskRCNNWithHOI(score_thresh=config["score_thresh"])
    model.hoi_head = HOIHead(dropout=config["dropout"], use_union=config["use_union"],
                             use_masks=config["use_masks"], use_pose=config["use_pose"])
    model.hoi_head.load_state_dict(torch.load(weights, map_location="cpu"))
    model.hoi_config = config
    if config["use_pose"]:
        model.keypoint_model = keypointrcnn_resnet50_fpn(weights=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT).eval()
    else:
        model.keypoint_model = None
    return model.to(device).eval()


@torch.no_grad()
def predict(model, image: Image.Image):
    """
    Renvoie un dict :
        'pairs' : toutes les paires (personne, objet), triées par score d'interaction décroissant, chacune avec
                  'person_box', 'object_box' (pixels), 'object', 'probs' (not concerned, using, passif),
                  'label' (après seuils de taille et suppression des doublons), 'status' ('', 'trop petite'
                  ou 'doublon'), 'person_idx', 'object_idx', 'person_det', 'object_det' (indices dans les
                  détections)
        'relations' : sous-ensemble des paires dont le label est using ou passif, triées par confiance
        'detections' : sortie de Mask R-CNN (boîtes, labels, scores, masques)
        'others' : boîtes des personnes / objets détectés (score > seuil)
    """
    device = next(model.parameters()).device
    config, head = model.hoi_config, model.hoi_head
    tensor = TF.to_tensor(image.convert("RGB")).to(device)
    feats = model.extract_features([tensor], pair_extras=head.use_union or head.use_masks)[0]
    det = {k: v.cpu() for k, v in feats['detections'].items()}
    w, h = image.size
    scale = torch.tensor([w, h, w, h])

    result = {'detections': det, 'pairs': [], 'relations': [],
              'others': [b for b in torch.cat([feats['h_boxes'], feats['o_boxes']]).cpu() * scale]}
    if len(feats['h_boxes']) == 0 or len(feats['o_boxes']) == 0:
        return result

    extra = {}
    if head.use_union:
        extra['union_feats'] = feats['union_feats']
    if head.use_masks:
        extra['pair_masks'] = feats['pair_masks']
    if head.use_pose:
        person_px = det['boxes'][feats['h_det_idx'].cpu()]
        kp_out = {k: v.cpu() for k, v in model.keypoint_model([tensor])[0].items()}
        kp, found = match_keypoints(person_px, kp_out, tensor.shape[-2:])
        extra['kp'], extra['kp_found'] = kp.to(device), found.to(device)

    logits, pair_boxes = head(feats['h_feats'].float(), feats['o_feats'].float(),
                              feats['h_boxes'], feats['o_boxes'], extra)
    probs = torch.softmax(logits, dim=1).cpu()
    h_boxes, o_boxes = feats['h_boxes'].cpu(), feats['o_boxes'].cpu()
    n_h, n_o = len(h_boxes), len(o_boxes)
    pred_raw = probs.argmax(dim=1)
    pred = pair_nms(h_boxes, o_boxes, probs, pred_raw)
    small = too_small(h_boxes.repeat_interleave(n_o, dim=0), o_boxes.repeat(n_h, 1), (w, h),
                      config['min_person_px'], config['min_object_px'])
    pair_boxes = pair_boxes.cpu() * torch.cat([scale, scale])
    object_labels = feats['o_labels'].cpu().repeat(n_h)

    for k in range(len(probs)):
        status = "trop petite" if small[k] else ("doublon" if pred_raw[k] != 0 and pred[k] == 0 else "")
        label = "not concerned" if (status or pred[k] == 0) else HOI_CLASSES[int(pred[k])]
        result['pairs'].append({
            'person_box': pair_boxes[k, :4].tolist(), 'object_box': pair_boxes[k, 4:].tolist(),
            'object': OBJECT_NAMES[int(object_labels[k])], 'probs': probs[k].tolist(),
            'label': label, 'status': status,
            'person_idx': k // n_o, 'object_idx': k % n_o,
            'person_det': feats['h_det_idx'][k // n_o].item(), 'object_det': feats['o_det_idx'][k % n_o].item()})
    result['pairs'].sort(key=lambda p: max(p['probs'][1:]), reverse=True)
    result['relations'] = sorted((p for p in result['pairs'] if p['label'] != "not concerned"),
                                 key=lambda p: -max(p['probs'][1:]))
    return result


def confidence(pair):
    return max(pair['probs'][1:])


def describe(result):
    """Phrase courte résumant les relations prédites."""
    if not result['pairs']:
        return "aucune paire personne / vélo ou skateboard"
    rels = result['relations']
    if not rels:
        return "aucune relation prédite"
    shown = " ; ".join(f"{p['label']} — {p['object']} ({confidence(p):.0%})" for p in rels[:3])
    more = f" ; +{len(rels) - 3}" if len(rels) > 3 else ""
    return f"{len(rels)} relation{'s' if len(rels) > 1 else ''} : {shown}{more}"


def _font(size):
    # DejaVu Sans est fournie avec matplotlib (déjà en dépendance) et gère les accents
    try:
        from matplotlib import font_manager
        return ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), size)
    except Exception:
        return ImageFont.load_default()


def draw(image: Image.Image, result, show_masks=True, banner=True):
    """
    Dessine les détections en gris et chaque relation prédite dans sa couleur : boîte de la personne, boîte de
    l'objet (même couleur), trait entre les deux et étiquette « interaction — objet (confiance) ».
    """
    img = image.convert("RGB").copy()
    w, h = img.size
    lw = max(2, round(min(w, h) / 200))
    font = _font(max(13, round(min(w, h) / 32)))
    relations = result['relations'][:MAX_DRAWN]

    if relations and show_masks and 'masks' in result['detections']:
        overlay = np.array(img, dtype=np.float32)
        for k, p in enumerate(relations):
            color = np.array(RELATION_COLORS[k % len(RELATION_COLORS)])
            for idx in (p['person_det'], p['object_det']):
                mask = result['detections']['masks'][idx, 0].numpy() > 0.5
                overlay[mask] = 0.6 * overlay[mask] + 0.4 * color
        img = Image.fromarray(overlay.astype(np.uint8))

    d = ImageDraw.Draw(img)
    drawn = [b for p in relations for b in (p['person_box'], p['object_box'])]
    for box in result['others']:
        if not any(np.allclose(box.tolist(), m, atol=1) for m in drawn):
            d.rectangle(box.tolist(), outline=GREY, width=max(1, lw // 2))

    tags = []
    for k, p in enumerate(relations):
        color = RELATION_COLORS[k % len(RELATION_COLORS)]
        d.rectangle(p['person_box'], outline=color, width=lw)
        d.rectangle(p['object_box'], outline=color, width=lw)
        centers = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in (p['person_box'], p['object_box'])]
        d.line(centers, fill=color, width=lw)
        for c in centers:
            d.ellipse([c[0] - 2 * lw, c[1] - 2 * lw, c[0] + 2 * lw, c[1] + 2 * lw], fill=color)
        # étiquette ancrée sur la boîte de l'objet (deux relations d'une même personne ne se superposent pas)
        tags.append((p['object_box'][0], p['object_box'][1], color,
                     f"{p['label']} — {p['object']} {confidence(p):.0%}"))
    placed = []
    for x, y, color, text in tags:
        tw, th = d.textbbox((0, 0), text, font=font)[2:]
        pad = max(2, lw)
        bw, bh = tw + 2 * pad, th + 2 * pad
        x = min(max(0, x), max(0, w - bw))
        y = min(max(0, y - bh), max(0, h - bh))
        for _ in range(len(tags)):  # décale vers le bas tant que l'étiquette en recouvre une autre
            if not any(x < px + pw and px < x + bw and y < py + ph and py < y + bh for px, py, pw, ph in placed):
                break
            y = min(y + bh, max(0, h - bh))
        placed.append((x, y, bw, bh))
        d.rectangle([x, y, x + bw, y + bh], fill=color)
        d.text((x + pad, y + pad), text, fill=(255, 255, 255), font=font)

    if banner:
        n = len(result['relations'])
        text = f"{n} relation{'s' if n > 1 else ''}" if n else "aucune relation"
        if n > MAX_DRAWN:
            text += f" ({MAX_DRAWN} affichées)"
        tw, th = d.textbbox((0, 0), text, font=font)[2:]
        pad = lw * 2
        d.rectangle([0, h - th - 2 * pad, tw + 2 * pad, h], fill=(0, 0, 0))
        d.text((pad, h - th - pad), text, fill=(255, 255, 255), font=font)
    return img
