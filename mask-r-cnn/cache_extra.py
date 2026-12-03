"""
Cache complémentaire pour les expériences A3 (informations supplémentaires pour la tête HOI).

Pour chaque image du dataset, dans le même ordre que data/cache/features.pt (cache_features.py) :
  - 'union_feats' [N_paires, 256, 7, 7] : features RoI de la boîte englobant chaque paire (personne, objet) ;
  - 'pair_masks' [N_paires, 2, 32, 32] : masques de la personne et de l'objet dans cette boîte ;
  - 'kp' [N_h, 17, 3] : keypoints de chaque personne détectée (x, y normalisés dans l'image, score),
    donnés par Keypoint R-CNN (torchvision, pré-entraîné COCO, gelé) ; 'kp_found' [N_h] : personne
    associée à une détection de Keypoint R-CNN (IoU des boîtes > 0,5), sinon keypoints à zéro.

Le cache de base n'est pas modifié : les détections sont recalculées et on vérifie qu'elles sont identiques.

Usage (depuis la racine du repo, après cache_features.py) :
    python mask-r-cnn/cache_extra.py
"""
import argparse
import os
import sys
import time

import torch
from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights, keypointrcnn_resnet50_fpn
from torchvision.ops import box_iou
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from custom_dl import HOIDataset  # noqa: E402
from mask_rcnn import MaskRCNNWithHOI  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def match_keypoints(person_boxes, kp_out, size):
    """Keypoints de chaque personne de Mask R-CNN : détection de Keypoint R-CNN de meilleure IoU (> 0,5)."""
    h, w = size
    kp = torch.zeros(len(person_boxes), 17, 3)
    found = torch.zeros(len(person_boxes), dtype=torch.bool)
    if len(person_boxes) and len(kp_out['boxes']):
        iou = box_iou(person_boxes, kp_out['boxes'])
        best, j = iou.max(dim=1)
        for i in range(len(person_boxes)):
            if best[i] > 0.5:
                pts = kp_out['keypoints'][j[i]]
                kp[i, :, 0] = pts[:, 0] / w
                kp[i, :, 1] = pts[:, 1] / h
                kp[i, :, 2] = kp_out['keypoints_scores'][j[i]]
                found[i] = True
    return kp, found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default=os.path.join(REPO_ROOT, "data", "cache", "features.pt"))
    parser.add_argument("--root-dir", default=os.path.join(REPO_ROOT, "data"))
    parser.add_argument("--out", default=os.path.join(REPO_ROOT, "data", "cache", "features_extra.pt"))
    parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    parser.add_argument("--limit", type=int, default=0, help="seulement les N premières images (test)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    base = torch.load(args.base)
    dataset = HOIDataset(os.path.join(REPO_ROOT, base['json_file']), args.root_dir)
    model = MaskRCNNWithHOI(score_thresh=base['score_thresh']).to(args.device).eval()
    kp_model = keypointrcnn_resnet50_fpn(weights=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT).to(args.device).eval()

    extras, start = [], time.time()
    n = args.limit or len(dataset)
    for idx in tqdm(range(n), desc="Cache A3", mininterval=30):
        rec = base['records'][idx]
        assert rec['image_id'] == dataset.image_ids[idx]
        image, _ = dataset[idx]
        image = image.to(args.device)
        with torch.no_grad():
            f = model.extract_features([image], pair_extras=True)[0]
            kp_out = kp_model([image])[0]
        # les détections doivent être celles du cache de base (même modèle, même image)
        assert torch.allclose(f['h_boxes'].cpu(), rec['h_boxes'], atol=1e-4)
        assert torch.allclose(f['o_boxes'].cpu(), rec['o_boxes'], atol=1e-4)
        person_px = f['detections']['boxes'][f['h_det_idx']]
        kp, found = match_keypoints(person_px.cpu(), {k: v.cpu() for k, v in kp_out.items()}, image.shape[-2:])
        extras.append({
            'image_id': rec['image_id'],
            'union_feats': f['union_feats'].half().cpu(),
            'pair_masks': f['pair_masks'].half().cpu(),
            'kp': kp,
            'kp_found': found,
        })

    torch.save({'base': os.path.relpath(args.base, REPO_ROOT), 'records': extras}, args.out)
    n_p = sum(len(e['kp_found']) for e in extras)
    n_f = sum(int(e['kp_found'].sum()) for e in extras)
    print(f"{len(extras)} images -> {args.out} ({os.path.getsize(args.out) / 1e6:.0f} Mo, "
          f"{time.time() - start:.0f} s) ; keypoints trouvés pour {n_f}/{n_p} personnes")


if __name__ == "__main__":
    main()
