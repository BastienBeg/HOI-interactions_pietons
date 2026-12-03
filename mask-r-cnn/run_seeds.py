"""
Mesure la variance des résultats : entraîne la tête HOI avec plusieurs graines
(split train/val/test et initialisation différents) et agrège les métriques de test.

Usage (depuis la racine du repo, après cache_features.py) :
    python mask-r-cnn/run_seeds.py
"""
import json
import os
import statistics
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join("mask-r-cnn", "results", "seeds")
SEEDS = [0, 1, 2, 3, 4]
NUM_EPOCHS = 40  # la meilleure epoch en validation se situe avant 15 sur la baseline
KEYS = ["TP_acc_global", "TP_f1_global", "TP_acc_velo", "TP_acc_skate",
        "BP_acc_global", "BP_f1_global", "BP_acc_velo", "BP_acc_skate", "paire_detectee"]


def aggregate(out_dir):
    runs = [json.load(open(os.path.join(out_dir, f"s{s}", "metrics.json"))) for s in SEEDS]
    summary = {"seeds": SEEDS, "num_epochs": NUM_EPOCHS, "n_test": runs[0]["n_test"],
               "best_epochs": [r["best_epoch"] for r in runs], "test": {}}
    for k in KEYS:
        values = [r["test"][k] for r in runs]
        summary["test"][k] = {"mean": statistics.mean(values), "std": statistics.stdev(values), "values": values}
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    for k, v in summary["test"].items():
        print(f"{k:15s} {v['mean']:.3f} ± {v['std']:.3f}")


if __name__ == "__main__":
    if "--aggregate-only" not in sys.argv:
        for s in SEEDS:
            cfg_path = os.path.join(REPO_ROOT, OUT_DIR, f"s{s}", "config.json")
            os.makedirs(os.path.dirname(cfg_path), exist_ok=True)
            with open(cfg_path, "w") as f:
                json.dump({"seed": s, "num_epochs": NUM_EPOCHS, "output_dir": f"{OUT_DIR}/s{s}",
                           "weights_out": f"{OUT_DIR}/s{s}/hoi_head.pth"}, f)
            subprocess.run([sys.executable, os.path.join(REPO_ROOT, "mask-r-cnn", "train_head.py"),
                            "--config", cfg_path], check=True)
    aggregate(os.path.join(REPO_ROOT, OUT_DIR))
