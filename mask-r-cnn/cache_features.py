"""
Pré-calcule les sorties de Mask R-CNN (gelé) pour toutes les images du dataset.

Mask R-CNN n'est pas entraîné : ses détections et ses features RoI sont identiques à chaque
epoch. On les calcule donc une seule fois (~1 s/image sur CPU) et on entraîne ensuite la tête
HOI directement sur ce cache (quelques secondes par epoch au lieu de plusieurs minutes).

Usage (depuis la racine du repo) :
    python mask-r-cnn/cache_features.py
"""
import argparse
import os
import sys
import time

import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from custom_dl import HOIDataset  # noqa: E402
from mask_rcnn import MaskRCNNWithHOI  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", default=os.path.join(REPO_ROOT, "data", "dataset.json"))
    parser.add_argument("--root-dir", default=os.path.join(REPO_ROOT, "data"))
    parser.add_argument("--out", default=os.path.join(REPO_ROOT, "data", "cache", "features.pt"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.set_num_threads(os.cpu_count())
    dataset = HOIDataset(args.json, args.root_dir)
    model = MaskRCNNWithHOI().to(args.device).eval()

    records = []
    start = time.time()
    for idx in tqdm(range(len(dataset)), desc="Extraction des features", mininterval=10):
        image, target = dataset[idx]
        feats = model.extract_features([image.to(args.device)], with_masks=False)[0]
        records.append({
            'image_id': dataset.image_ids[idx],
            'object_type': target['object_type'].item(),  # 2 vélo, 41 skateboard
            'hoi_label': target['hoi_label'].item(),      # 1 using, 2 passif
            'gt_boxes': target['boxes'],                  # [personne, objet], normalisées (x1, y1, x2, y2)
            # features en float16 pour diviser la taille du cache par deux
            'h_feats': feats['h_feats'].half().cpu(),
            'o_feats': feats['o_feats'].half().cpu(),
            'h_boxes': feats['h_boxes'].cpu(),
            'o_boxes': feats['o_boxes'].cpu(),
            'o_labels': feats['o_labels'].cpu(),
        })

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({'json_file': os.path.relpath(args.json, REPO_ROOT),
                'score_thresh': model.score_thresh,
                'records': records}, args.out)
    print(f"{len(records)} images en cache -> {args.out} "
          f"({os.path.getsize(args.out) / 1e6:.0f} Mo, {time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
