"""
Évaluation par validation croisée, pour comparer des variantes avec moins de bruit qu'un seul jeu de test.

Le jeu de test de 156 images donne des écarts-types d'environ 3 points entre graines : trop pour voir un gain
de 1 ou 2 points. Ici, chaque image est prédite une fois par un modèle qui ne l'a pas vue (validation croisée
stratifiée en 5 blocs ; dans les 4 blocs restants, 85 % pour l'entraînement et 15 % pour choisir l'epoch).
Les métriques portent donc sur les 1033 images. On répète avec 3 découpages différents, les mêmes pour
toutes les variantes : les comparaisons sont appariées.

Sorties dans mask-r-cnn/results/cv/<nom>/ : summary.json (métriques par répétition, moyenne, écart-type)
et predictions.csv (prédiction de chaque image à chaque répétition).

Usage (depuis la racine du repo) :
    python mask-r-cnn/cv_eval.py                                              # baseline
    python mask-r-cnn/cv_eval.py --config mask-r-cnn/configs/a3/pose.json     # variante
    python mask-r-cnn/cv_eval.py --compare                                     # tableau comparatif
"""
import argparse
import glob
import json
import os
import random
import statistics
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_head import (DEFAULT_CONFIG, REPO_ROOT, fit, load_records, metrics_from,  # noqa: E402
                        predict_records, stratified_folds, stratified_split)

OUT_ROOT = os.path.join(REPO_ROOT, "mask-r-cnn", "results", "cv")
KEYS = ["TP_acc_global", "TP_f1_global", "TP_acc_velo", "TP_acc_skate",
        "BP_acc_global", "BP_f1_global", "BP_acc_velo", "BP_acc_skate"]


def run(config, overrides, name, repeats, folds, epochs):
    config = dict(DEFAULT_CONFIG, **overrides, num_epochs=epochs)
    records = load_records(config)
    out_dir = os.path.join(OUT_ROOT, name)
    os.makedirs(out_dir, exist_ok=True)
    per_repeat, rows = [], []
    for r in range(repeats):
        preds = {k: [] for k in ('image_id', 'y_true', 'obj', 'pred_bp', 'pred_tp', 'found', 'losses')}
        best_epochs = []
        for k, fold in enumerate(stratified_folds(records, folds, seed=100 + r)):
            held_out = set(fold)
            rest = [rec for i, rec in enumerate(records) if i not in held_out]
            train, val, _ = stratified_split(rest, [0.85, 0.15, 0.0], seed=10 * r + k)
            random.seed(1000 * r + k)
            torch.manual_seed(1000 * r + k)
            head, best, _ = fit(train, val, config, verbose=False)
            best_epochs.append(best['epoch'])
            p = predict_records(head, [records[i] for i in fold])
            for key in preds:
                preds[key] += p[key]
        m = metrics_from(preds)
        m['best_epochs'] = best_epochs
        per_repeat.append(m)
        rows += [{'repetition': r, 'image_id': i, 'objet': o, 'label': y, 'pred_bp': b, 'pred_tp': t}
                 for i, o, y, b, t in zip(preds['image_id'], preds['obj'], preds['y_true'],
                                          preds['pred_bp'], preds['pred_tp'])]
        print(f"[{name}] répétition {r + 1}/{repeats} : TP acc {m['TP_acc_global']:.3f}  "
              f"F1 {m['TP_f1_global']:.3f}  BP acc {m['BP_acc_global']:.3f}  (epochs {best_epochs})")

    summary = {'overrides': overrides, 'threads': torch.get_num_threads(), 'repeats': repeats, 'folds': folds, 'num_epochs': epochs,
               'n_images': len(records), 'per_repeat': per_repeat,
               'mean': {k: statistics.mean(m[k] for m in per_repeat) for k in KEYS},
               'std': {k: statistics.stdev(m[k] for m in per_repeat) if repeats > 1 else 0.0 for k in KEYS}}
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "predictions.csv"), index=False)


def compare():
    """Tableau de toutes les variantes, avec l'écart apparié à la baseline (mêmes découpages)."""
    base_dir = os.path.join(OUT_ROOT, "baseline")
    base = json.load(open(os.path.join(base_dir, "summary.json")))
    base_pred = pd.read_csv(os.path.join(base_dir, "predictions.csv"), dtype={'image_id': str})
    cols = [("TP_acc_global", "Acc. TP"), ("TP_f1_global", "F1 TP"), ("TP_acc_velo", "TP vélo"),
            ("TP_acc_skate", "TP skate"), ("BP_acc_global", "Acc. BP"), ("BP_f1_global", "F1 BP")]
    lines = ["# Comparaison des variantes en validation croisée", "",
             f"Validation croisée en 5 blocs sur les {base['n_images']} images, répétée {base['repeats']} fois avec "
             "des découpages différents (les mêmes pour toutes les variantes). Moyenne ± écart-type entre "
             "répétitions, en %. Δ F1 TP : écart apparié à la baseline (moyenne ± écart-type des écarts par "
             "répétition, en points). Gagnées / perdues : images que la variante classe bien (TP) et la baseline "
             "mal, et l'inverse, cumulées sur les répétitions. Généré par `cv_eval.py --compare`.", "",
             "| Variante | Paramètres | " + " | ".join(c[1] for c in cols) + " | Δ F1 TP | Gagnées / perdues |",
             "|---|---|" + "---|" * (len(cols) + 2)]
    entries = []
    for path in sorted(glob.glob(os.path.join(OUT_ROOT, "*", "summary.json"))):
        name = os.path.basename(os.path.dirname(path))
        s = json.load(open(path))
        deltas = [100 * (a['TP_f1_global'] - b['TP_f1_global']) for a, b in zip(s['per_repeat'], base['per_repeat'])]
        pred = pd.read_csv(os.path.join(os.path.dirname(path), "predictions.csv"), dtype={'image_id': str})
        mg = pred.merge(base_pred, on=['repetition', 'image_id'], suffixes=('', '_b'))
        ok, ok_b = mg['pred_tp'] == mg['label'], mg['pred_tp_b'] == mg['label']
        entries.append((name, s, deltas, int((ok & ~ok_b).sum()), int((~ok & ok_b).sum())))
    entries.sort(key=lambda e: (e[0] != "baseline", -statistics.mean(e[2])))
    for name, s, deltas, won, lost in entries:
        params = ", ".join(f"{k}={v}" for k, v in s['overrides'].items()) or "—"
        d = "—" if name == "baseline" else f"{statistics.mean(deltas):+.1f} ± {statistics.stdev(deltas):.1f}"
        wl = "—" if name == "baseline" else f"{won} / {lost}"
        lines.append(f"| {name} | {params} | " + " | ".join(
            f"{100 * s['mean'][k]:.1f} ± {100 * s['std'][k]:.1f}" for k, _ in cols) + f" | {d} | {wl} |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_ROOT, "README.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="JSON des paramètres qui changent par rapport à la baseline")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=30, help="la meilleure epoch arrive avant 25 sur la baseline")
    parser.add_argument("--threads", type=int, default=4,
                        help="fixé pour toutes les variantes : le résultat d'un entraînement dépend du nombre de threads")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if args.compare:
        compare()
    else:
        overrides = {}
        if args.config:
            with open(args.config) as f:
                overrides = json.load(f)
        name = os.path.splitext(os.path.basename(args.config))[0] if args.config else "baseline"
        torch.set_num_threads(args.threads)
        run(DEFAULT_CONFIG, overrides, name, args.repeats, args.folds, args.epochs)
