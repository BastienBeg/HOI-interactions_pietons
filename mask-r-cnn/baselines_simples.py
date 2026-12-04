"""
Baselines sans apprentissage, évaluées comme notre modèle (mêmes 988 images, même appariement, mêmes seuils de
taille, même suppression des doublons, mêmes métriques) sur les paires détectées par Mask R-CNN :
  - « toutes using » : chaque paire (personne, objet) détectée est prédite using ;
  - « recouvrement » : using si la boîte de la personne et celle de l'objet se recouvrent (au moins un pixel),
    sinon pas de relation.
Elles ne prédisent jamais passif : leur F1 passif est nul. Elles donnent le point de départ à comparer
à la tête apprise.

Usage (depuis la racine du repo) : python mask-r-cnn/baselines_simples.py
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pair_utils import overlap_min  # noqa: E402
from train_v2 import REPO_ROOT, V2_CONFIG, load_v2, metrics_v2, predict_v2  # noqa: E402


def all_using(rec):
    probs = torch.zeros(len(rec['h_boxes']) * len(rec['o_boxes']), 3)
    probs[:, 1] = 1.0
    return probs


def overlap_using(rec):
    n = len(rec['h_boxes']) * len(rec['o_boxes'])
    probs = torch.zeros(n, 3)
    touching = (overlap_min(rec['h_boxes'], rec['o_boxes']) > 0).reshape(-1)  # k = i * n_o + j
    probs[touching, 1] = 1.0
    probs[~touching, 0] = 1.0
    return probs


def main():
    records = load_v2(V2_CONFIG)
    out = {'n_images': len(records)}
    for name, fn in (("toutes_using", all_using), ("recouvrement", overlap_using)):
        out[name] = metrics_v2(predict_v2(None, records, probs_of=fn))
        m = out[name]
        print(f"{name:14s} F1 {m['F1_rel_global']:.3f}  using {m['using_f1_global']:.3f}  passif {m['passif_f1_global']:.3f}  "
              f"précision {m['precision_global']:.3f}  rappel {m['rappel_global']:.3f}")
    out_dir = os.path.join(REPO_ROOT, "mask-r-cnn", "results", "v2", "baselines_simples")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
