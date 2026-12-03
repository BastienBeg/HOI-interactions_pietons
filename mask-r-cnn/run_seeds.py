"""
Mesure la variance des résultats : entraîne la tête HOI avec plusieurs graines
(split train/val/test et initialisation différents) et agrège les métriques de test.

Usage (depuis la racine du repo, après cache_features.py) :
    python mask-r-cnn/run_seeds.py                                   # baseline -> results/seeds/
    python mask-r-cnn/run_seeds.py --config mask-r-cnn/configs/experiences/dropout_03.json
                                                                     # variante -> results/experiences/dropout_03/
    python mask-r-cnn/run_seeds.py --aggregate-only [--config ...]   # ré-agrège sans réentraîner
"""
import argparse
import json
import os
import statistics
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = [0, 1, 2, 3, 4]
NUM_EPOCHS = 40  # la meilleure epoch en validation se situe avant 15 sur la baseline
KEYS = ["TP_acc_global", "TP_f1_global", "TP_acc_velo", "TP_acc_skate",
        "BP_acc_global", "BP_f1_global", "BP_acc_velo", "BP_acc_skate", "paire_detectee"]


def aggregate(out_dir, overrides):
    runs = [json.load(open(os.path.join(out_dir, f"s{s}", "metrics.json"))) for s in SEEDS]
    summary = {"seeds": SEEDS, "num_epochs": NUM_EPOCHS, "overrides": overrides, "n_test": runs[0]["n_test"],
               "best_epochs": [r["best_epoch"] for r in runs], "test": {}}
    for k in KEYS:
        values = [r["test"][k] for r in runs]
        summary["test"][k] = {"mean": statistics.mean(values), "std": statistics.stdev(values), "values": values}
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    for k, v in summary["test"].items():
        print(f"{k:15s} {v['mean']:.3f} ± {v['std']:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="JSON des paramètres qui changent par rapport à la baseline")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    overrides = {}
    if args.config:
        with open(args.config) as f:
            overrides = json.load(f)
        name = os.path.splitext(os.path.basename(args.config))[0]
        out_rel = os.path.join("mask-r-cnn", "results", "experiences", name)
    else:
        out_rel = os.path.join("mask-r-cnn", "results", "seeds")

    if not args.aggregate_only:
        for s in SEEDS:
            cfg_path = os.path.join(REPO_ROOT, out_rel, f"s{s}", "config.json")
            os.makedirs(os.path.dirname(cfg_path), exist_ok=True)
            with open(cfg_path, "w") as f:
                json.dump({**overrides, "seed": s, "num_epochs": NUM_EPOCHS, "output_dir": f"{out_rel}/s{s}",
                           "weights_out": f"{out_rel}/s{s}/hoi_head.pth"}, f)
            subprocess.run([sys.executable, os.path.join(REPO_ROOT, "mask-r-cnn", "train_head.py"),
                            "--config", cfg_path], check=True, stdout=subprocess.DEVNULL)
    aggregate(os.path.join(REPO_ROOT, out_rel), overrides)
