"""
Cache du dataset v2 (data/annotations_v2.json : toutes les relations personne / objet de chaque image,
labels fins du guide docs/guide_annotation.md).

Pour chaque image annotée : détections et features de Mask R-CNN (comme cache_features.py), informations
complémentaires (comme cache_extra.py : boîtes d'union, masques des paires, keypoints) et relations annotées
(boîtes COCO normalisées, catégorie de l'objet, label fin).
Si les caches v1 (features.pt, features_extra.pt) existent, leurs images sont reprises telles quelles (même
modèle, mêmes images) et seules les nouvelles passent dans les réseaux ; sinon tout est calculé ici
(~1 s par image sur CPU pour Mask R-CNN, autant pour Keypoint R-CNN).

Usage (depuis la racine du repo, après prepare_v2.py et l'annotation) :
    python mask-r-cnn/cache_v2.py
"""
import argparse
import json
import os
import sys
import time

import torch
from PIL import Image
from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights, keypointrcnn_resnet50_fpn
from torchvision.transforms.functional import to_tensor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mask_rcnn import MaskRCNNWithHOI, match_keypoints  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO_ROOT, "data")
COCO_TO_LABEL = {"bicycle": 2, "skateboard": 41}


def relations_of(entry, ann):
    """Relations annotées de l'image, avec les boîtes COCO converties en (x1, y1, x2, y2) normalisées."""
    W, H = entry["largeur"], entry["hauteur"]
    inst = {i["id"]: i for i in entry["instances"]}

    def box(i):
        x, y, w, h = inst[i]["bbox"]
        return [x / W, y / H, (x + w) / W, (y + h) / H]

    return [{"h_box": box(p["personne"]), "o_box": box(p["objet"]),
             "o_label": COCO_TO_LABEL[inst[p["objet"]]["categorie"]], "label": p["label"],
             "personne": p["personne"], "objet": p["objet"]} for p in ann["paires"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.join(DATA, "cache", "features_v2.pt"))
    parser.add_argument("--threads", type=int, default=os.cpu_count())
    parser.add_argument("--limit", type=int, default=0, help="seulement les N premières images (test)")
    parser.add_argument("--sans-cache-v1", action="store_true", help="recalcule tout, sans réutiliser les caches v1")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    with open(os.path.join(DATA, "annotations_v2.json")) as f:
        annotations = json.load(f)["images"]
    with open(os.path.join(DATA, "coco_subset.json")) as f:
        subset = json.load(f)
    # caches v1 (facultatifs) : s'ils existent, leurs images sont reprises telles quelles
    v1_base, v1_extra = (os.path.join(DATA, "cache", f) for f in ("features.pt", "features_extra.pt"))
    cached, score_thresh = {}, 0.5
    if os.path.exists(v1_base) and os.path.exists(v1_extra) and not args.sans_cache_v1:
        base, extra = torch.load(v1_base), torch.load(v1_extra)
        score_thresh = base["score_thresh"]
        cached = {r["image_id"]: {**r, **e} for r, e in zip(base["records"], extra["records"])}

    model = kp_model = None
    records, n_new, start = [], 0, time.time()
    todo = [(k, a) for k, a in sorted(annotations.items()) if a["statut"] == "annotee"]
    for image_id, ann in (todo[:args.limit] if args.limit else todo):
        if image_id in cached:
            c = cached[image_id]
            feats = {k: c[k] for k in ('h_feats', 'o_feats', 'h_boxes', 'o_boxes', 'o_labels',
                                       'union_feats', 'pair_masks', 'kp', 'kp_found')}
        else:
            if model is None:
                model = MaskRCNNWithHOI(score_thresh=score_thresh).eval()
                kp_model = keypointrcnn_resnet50_fpn(weights=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT).eval()
            image = to_tensor(Image.open(os.path.join(DATA, "raw_images", f"{image_id}.jpg")).convert("RGB"))
            with torch.no_grad():
                f = model.extract_features([image], pair_extras=True)[0]
                kp_out = kp_model([image])[0]
            kp, found = match_keypoints(f['detections']['boxes'][f['h_det_idx']], kp_out, image.shape[-2:])
            feats = {'h_feats': f['h_feats'].half(), 'o_feats': f['o_feats'].half(), 'h_boxes': f['h_boxes'],
                     'o_boxes': f['o_boxes'], 'o_labels': f['o_labels'], 'union_feats': f['union_feats'].half(),
                     'pair_masks': f['pair_masks'].half(), 'kp': kp, 'kp_found': found}
            n_new += 1
        records.append({'image_id': image_id, 'source': subset[image_id]['source'],
                        'relations': relations_of(subset[image_id], ann), **feats})

    torch.save({'annotations': 'data/annotations_v2.json', 'score_thresh': score_thresh,
                'records': records}, args.out)
    print(f"{len(records)} images ({n_new} nouvelles, {time.time() - start:.0f} s) -> {args.out} "
          f"({os.path.getsize(args.out) / 1e6:.0f} Mo)")


if __name__ == "__main__":
    main()
