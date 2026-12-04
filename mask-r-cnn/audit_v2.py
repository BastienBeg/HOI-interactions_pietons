"""
Prépare la relecture ciblée des annotations v2.

Une tête HOI est entraînée en validation croisée (5 blocs) : chaque image est prédite par un modèle qui ne l'a
pas vue. On liste ensuite, par ordre de priorité :
  1. les relations annotées que le modèle classe dans l'autre interaction avec une forte confiance ;
  2. les paires où le modèle voit une relation avec une forte confiance alors qu'aucune n'est annotée
     (relation oubliée, ou faux positif du modèle) ;
  3. les relations `incertain` (pour trancher, avec l'avis du modèle) ;
  4. les skateboards `sur_arret` (règle « assis à côté, les pieds sur la planche » ajoutée après l'annotation).
Les paires sous les seuils de taille de train_v2 (personne < 50 px, objet < 20 px) sont écartées.

Sortie : mask-r-cnn/results/v2/audit/relecture.csv (image_id, note), à ouvrir dans l'outil d'annotation :
    python dataset_generation/annotation_app.py --liste mask-r-cnn/results/v2/audit/relecture.csv

Usage (depuis la racine du repo, après cache_v2.py) :
    python mask-r-cnn/audit_v2.py --config mask-r-cnn/configs/a3/masques_pose.json
"""
import argparse
import json
import os
import random
import sys

import pandas as pd
import torch
from torchvision.ops import box_iou

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset_generation"))
from annotation_app import instances_of  # noqa: E402
from train_head import REPO_ROOT, fit, head_forward, stratified_folds, stratified_split  # noqa: E402
from train_v2 import V2_CONFIG, evaluate_v2, load_v2, targets_v2  # noqa: E402

CLASSES = {0: "aucune", 1: "using", 2: "passif"}


def coco_names(entry, boxes, category):
    """Nom (P1, V2...) de l'instance COCO qui correspond à chaque boîte détectée (IoU > 0,5), sinon '?'."""
    insts = [i for i in instances_of(entry) if (i["categorie"] == "person") == (category == "person")]
    if not insts or not len(boxes):
        return ["?"] * len(boxes)
    W, H = entry["largeur"], entry["hauteur"]
    gt = torch.tensor([[i["bbox"][0] / W, i["bbox"][1] / H, (i["bbox"][0] + i["bbox"][2]) / W,
                        (i["bbox"][1] + i["bbox"][3]) / H] for i in insts])
    iou = box_iou(boxes, gt)
    best, j = iou.max(dim=1)
    return [insts[j[k]]["nom"] if best[k] > 0.5 else "?" for k in range(len(boxes))]


def pair_too_small(entry, pair, config):
    """pair : 'P1–S2' (noms de l'outil d'annotation). Applique les seuils de taille de train_v2."""
    names = {i["nom"]: i for i in instances_of(entry)}
    h, o = (names.get(n) for n in pair.split("–"))
    if h is None or o is None:
        return False
    return h["bbox"][3] < config["min_person_px"] or (o["bbox"][2] * o["bbox"][3]) ** 0.5 < config["min_object_px"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=os.path.join(REPO_ROOT, "mask-r-cnn", "configs", "a3", "masques_pose.json"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seuil", type=float, default=0.7, help="confiance du modèle pour signaler un désaccord")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--bloc", type=int, default=-1, help="ne traite que ce bloc (0-4), pour paralléliser")
    parser.add_argument("--fusion", action="store_true", help="fusionne les blocs traités avec --bloc")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    with open(args.config) as f:
        config = dict(V2_CONFIG, **json.load(f), num_epochs=args.epochs)
    records = load_v2(config)
    with open(os.path.join(REPO_ROOT, "data", "coco_subset.json")) as f:
        subset = json.load(f)

    out_dir = os.path.join(REPO_ROOT, "mask-r-cnn", "results", "v2", "audit")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    folds = [] if args.fusion else stratified_folds(records, 5, seed=100)
    for k, fold in enumerate(folds):
        if args.bloc not in (-1, k):
            continue
        held_out = set(fold)
        rest = [r for i, r in enumerate(records) if i not in held_out]
        train, val, _ = stratified_split(rest, [0.85, 0.15, 0.0], seed=k)
        random.seed(1000 + k)
        torch.manual_seed(1000 + k)
        head, best, _ = fit(train, val, config, verbose=args.bloc != -1, targets_fn=targets_v2, eval_fn=evaluate_v2,
                            select="F1_rel_global", log_prefixes=('F1_rel',))
        head.eval()
        print(f"bloc {k + 1}/5 : epoch {best['epoch']}, F1 relations val {best['F1_rel_global']:.3f}")
        with torch.no_grad():
            for i in fold:
                rec = records[i]
                entry = subset[rec['image_id']]
                names = {}
                probs = None
                if rec['has_pairs']:
                    probs = torch.softmax(head_forward(head, rec), dim=1)
                    h_names = coco_names(entry, rec['h_boxes'], "person")
                    o_names = coco_names(entry, rec['o_boxes'], "objet")
                    n_o = len(o_names)
                    names = {p: f"{h_names[p // n_o]}–{o_names[p % n_o]}" for p in range(len(probs))}
                inst = {x["id"]: x["nom"] for x in instances_of(entry)}
                # relations annotées
                for r, p, c in zip(rec['relations'], rec['rel_idx'], rec['rel_class']):
                    pair = f"{inst.get(r['personne'], '?')}–{inst.get(r['objet'], '?')}"
                    base = f"{pair} annotée {r['label']}"
                    if p == -1 or probs is None:
                        if r['label'] == "incertain":
                            rows.append((3, 0.0, rec['image_id'], f"{base} (paire non détectée par Mask R-CNN)"))
                        continue
                    pr = probs[p]
                    pred = int(pr.argmax())
                    avis = f"modèle : {CLASSES[pred]} {pr[pred]:.0%}"
                    if c in (1, 2) and pred not in (0, c) and pr[pred] > args.seuil:
                        rows.append((1, float(pr[pred]), rec['image_id'], f"{base} ({CLASSES[c]}) ; {avis}"))
                    elif r['label'] == "incertain":
                        rows.append((3, float(pr[1:].max()), rec['image_id'], f"{base} ; {avis}"))
                    elif r['label'] == "sur_arret" and r['o_label'] == 41:
                        rows.append((4, float(pr[2]), rec['image_id'], f"{base} (règle assis à côté) ; {avis}"))
                # relations prédites sans annotation
                if probs is not None:
                    matched = set(rec['rel_idx'])
                    for p in range(len(probs)):
                        pred = int(probs[p].argmax())
                        if p not in matched and pred != 0 and probs[p][pred] > args.seuil:
                            rows.append((2, float(probs[p][pred]), rec['image_id'],
                                         f"{names[p]} sans relation annotée ; modèle : {CLASSES[pred]} "
                                         f"{probs[p][pred]:.0%}"))

    columns = ["priorite", "score", "image_id", "note"]
    if args.bloc != -1:
        pd.DataFrame(rows, columns=columns).to_csv(os.path.join(out_dir, f"bloc_{args.bloc}.csv"), index=False)
        return
    if args.fusion:
        rows = pd.concat([pd.read_csv(os.path.join(out_dir, f"bloc_{k}.csv"), dtype={"image_id": str})
                          for k in range(5)]).values.tolist()
    df = pd.DataFrame(rows, columns=columns)
    # paires dont la personne ou l'objet ne correspond à aucune instance COCO ('?') : impossibles à annoter
    # dans l'outil (détection absente des annotations COCO, ou boîte trop différente), on les écarte
    hors_coco = (df["priorite"] == 2) & df["note"].str.contains("?", regex=False)
    print(f"relations vues par le modèle sur une détection hors COCO, écartées : {int(hors_coco.sum())}")
    df = df[~hors_coco]
    # « sans relation annotée » alors que la paire COCO est annotée : Mask R-CNN a détecté deux fois la même
    # personne (ou le même objet), et la paire en double n'est pas appariée. L'annotation est correcte.
    with open(os.path.join(REPO_ROOT, "data", "annotations_v2.json")) as f:
        annotated = json.load(f)["images"]

    def already_annotated(r):
        if r["priorite"] != 2:
            return False
        names = {i["id"]: i["nom"] for i in instances_of(subset[r["image_id"]])}
        pairs = {f"{names.get(p['personne'])}–{names.get(p['objet'])}"
                 for p in annotated.get(r["image_id"], {}).get("paires", [])}
        return r["note"].split(" ")[0] in pairs

    doublons = df.apply(already_annotated, axis=1)
    print(f"paires en double (détection répétée d'une relation déjà annotée), écartées : {int(doublons.sum())}")
    df = df[~doublons]
    # paires sous les seuils de taille de train_v2 (ignorées à l'entraînement) : pas la peine de les relire
    small = df.apply(lambda r: pair_too_small(subset[r["image_id"]], r["note"].split(" ")[0], config), axis=1)
    print(f"paires trop petites pour juger (seuils {config['min_person_px']} / {config['min_object_px']} px), "
          f"écartées : {int(small.sum())}")
    df = df[~small]
    df = df.sort_values(["priorite", "score"], ascending=[True, False])
    df.round(3).to_csv(os.path.join(out_dir, "relecture.csv"), index=False)
    labels = {1: "désaccords forts", 2: "relations non annotées vues par le modèle", 3: "incertain",
              4: "skate sur_arret"}
    for prio, n in df.groupby("priorite").size().items():
        print(f"{labels[prio]} : {n}")
    print(f"{df['image_id'].nunique()} images à relire -> {os.path.relpath(out_dir, REPO_ROOT)}/relecture.csv")


if __name__ == "__main__":
    main()
