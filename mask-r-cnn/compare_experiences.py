"""
Compare les variantes entraînées avec run_seeds.py à la baseline (moyenne ± écart-type sur 5 graines,
jeu de test) et écrit le tableau dans mask-r-cnn/results/experiences/README.md.

Usage (depuis la racine du repo) :
    python mask-r-cnn/compare_experiences.py
"""
import glob
import json
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(REPO_ROOT, "mask-r-cnn", "results")
COLUMNS = [("TP_acc_global", "Acc. TP"), ("TP_f1_global", "F1 TP"), ("TP_acc_velo", "TP vélo"),
           ("TP_acc_skate", "TP skate"), ("BP_acc_global", "Acc. BP"), ("BP_f1_global", "F1 BP")]


def fmt(v, pct=True):
    return f"{100 * v['mean']:.1f} ± {100 * v['std']:.1f}" if pct else f"{v['mean']:.3f} ± {v['std']:.3f}"


def main():
    rows = [("baseline", {}, json.load(open(os.path.join(RESULTS, "seeds", "summary.json"))))]
    for path in sorted(glob.glob(os.path.join(RESULTS, "experiences", "*", "summary.json"))):
        s = json.load(open(path))
        rows.append((os.path.basename(os.path.dirname(path)), s.get("overrides", {}), s))
    base = rows[0][2]["test"]["TP_f1_global"]["mean"]
    rows[1:] = sorted(rows[1:], key=lambda r: -r[2]["test"]["TP_f1_global"]["mean"])

    lines = ["# Comparaison des variantes", "",
             "Moyenne ± écart-type sur 5 graines (split et initialisation différents), jeu de test, en %. "
             "Δ F1 TP : écart à la baseline en points. Généré par `compare_experiences.py`.", "",
             "| Variante | Paramètres | " + " | ".join(c[1] for c in COLUMNS) + " | Δ F1 TP |",
             "|---|---|" + "---|" * (len(COLUMNS) + 1)]
    for name, overrides, s in rows:
        params = ", ".join(f"{k}={v}" for k, v in overrides.items()) or "—"
        delta = 100 * (s["test"]["TP_f1_global"]["mean"] - base)
        lines.append(f"| {name} | {params} | " + " | ".join(fmt(s["test"][k]) for k, _ in COLUMNS)
                     + f" | {delta:+.1f} |")
    text = "\n".join(lines) + "\n"
    os.makedirs(os.path.join(RESULTS, "experiences"), exist_ok=True)
    with open(os.path.join(RESULTS, "experiences", "README.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
