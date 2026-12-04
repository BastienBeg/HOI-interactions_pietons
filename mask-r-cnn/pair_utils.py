"""
Post-traitement des paires (personne, objet), commun à l'évaluation (train_v2.py) et à la démo (inference.py) :
seuils de taille et suppression des paires en double.
"""
import torch

PAIR_NMS_OVERLAP = 0.8


def too_small(h_box, o_box, size, min_person_px, min_object_px):
    """
    Personne moins haute que min_person_px, ou objet de taille (racine de l'aire) < min_object_px.
    Boîtes normalisées (x1, y1, x2, y2) dans [0, 1], size = (largeur, hauteur) de l'image en pixels.
    """
    W, H = size
    h_height = (h_box[..., 3] - h_box[..., 1]) * H
    o_size = ((o_box[..., 2] - o_box[..., 0]) * W * (o_box[..., 3] - o_box[..., 1]) * H).clamp(min=0).sqrt()
    return (h_height < min_person_px) | (o_size < min_object_px)


def overlap_min(a, b):
    """Recouvrement rapporté à la plus petite des deux boîtes : vaut 1 si une boîte est incluse dans l'autre."""
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(dim=2)
    area = lambda x: (x[:, 2:] - x[:, :2]).clamp(min=0).prod(dim=1)  # noqa: E731
    return inter / torch.min(area(a)[:, None], area(b)[None, :]).clamp(min=1e-9)


def pair_nms(h_boxes, o_boxes, probs, pred):
    """
    Suppression des paires en double : quand Mask R-CNN détecte deux fois la même personne (ou le même objet),
    la relation apparaît sur deux paires presque identiques. Parmi les paires prédites using / passif, on garde
    la plus probable et on remet à not concerned celles dont la personne ET l'objet la recouvrent à plus de 80 %
    (recouvrement rapporté à la plus petite boîte : une détection partielle, le haut du corps par exemple,
    est incluse dans la détection complète mais leur IoU reste faible).
    probs [N_paires, 3] et pred [N_paires] suivent l'ordre des paires k = (k // N_o, k % N_o).
    """
    pred = pred.clone()
    n_o = len(o_boxes)
    cand = [k for k in range(len(pred)) if pred[k] != 0]
    cand.sort(key=lambda k: -float(probs[k, 1:].max()))
    ov_h = overlap_min(h_boxes, h_boxes)
    ov_o = overlap_min(o_boxes, o_boxes)
    kept = []
    for k in cand:
        if any(ov_h[k // n_o, j // n_o] > PAIR_NMS_OVERLAP and ov_o[k % n_o, j % n_o] > PAIR_NMS_OVERLAP
               for j in kept):
            pred[k] = 0
        else:
            kept.append(k)
    return pred
