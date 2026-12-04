"""
Baseline externe : UPT (Unary-Pairwise Transformer, Zhang et al., CVPR 2022), pré-entraîné sur HICO-DET et utilisé
tel quel, sans aucun entraînement sur nos données (zéro-shot).

UPT prédit des verbes HICO-DET (117 : ride, hold, sit_on...), pas nos deux classes. On garde donc pour chaque paire
(personne, vélo ou skateboard) le score de chaque verbe (extract), puis on les regroupe en using / passif avec une
table de correspondance (configs/upt_verbes.json) et on évalue exactement comme notre modèle (eval) : mêmes
images, même appariement aux relations annotées, mêmes seuils de taille, même suppression des doublons, mêmes
métriques (train_v2.predict_v2 / metrics_v2). Les deux étapes sont séparées pour pouvoir changer la table sans
relancer UPT.

Le code d'UPT (BSD-3-Clause) et ses poids ne sont pas inclus dans le repo :
    git clone https://github.com/fredzzhang/upt.git && cd upt && git submodule update --init detr hicodet
    poids UPT-R50 HICO-DET : lien « UPT Weights » du README d'UPT (Google Drive)
    pocket (bibliothèque d'UPT) : pip install --no-deps https://github.com/fredzzhang/pocket/archive/refs/heads/master.zip

Usage (depuis la racine du repo) :
    python mask-r-cnn/baseline_upt.py extract --upt-dir /chemin/upt --weights /chemin/upt-r50-hicodet.pt
    python mask-r-cnn/baseline_upt.py eval
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO_ROOT, "data")
OUTPUTS = os.path.join(DATA, "cache", "upt_outputs.pt")
VERB_CONFIG = os.path.join(REPO_ROOT, "mask-r-cnn", "configs", "upt_verbes.json")
RESULTS = os.path.join(REPO_ROOT, "mask-r-cnn", "results", "v2", "baseline_upt")
HICO_OBJECTS = {1: "bicycle", 36: "skateboard"}   # indices HICO-DET (= ordre des 80 classes COCO)
TO_OUR_LABEL = {1: 2, 36: 41}                      # -> étiquettes COCO utilisées dans nos caches
N_VERBS = 117


# ------------------------------------------------------------------------------------------------ extraction

def resize_like_detr(image, size=800, max_size=1333):
    """Redimensionnement du test d'UPT / DETR : petit côté à 800 px, grand côté plafonné à 1333 px."""
    import torchvision.transforms.functional as TF
    w, h = image.size
    lo, hi = min(w, h), max(w, h)
    if hi / lo * size > max_size:
        size = int(round(max_size * lo / hi))
    if (w <= h and w == size) or (h <= w and h == size):
        oh, ow = h, w
    elif w < h:
        ow, oh = size, int(size * h / w)
    else:
        oh, ow = size, int(size * w / h)
    return TF.resize(image, [oh, ow])


def build_upt(upt_dir, weights):
    """UPT-R50 sur CPU. Le code d'UPT suppose d'être lancé depuis son dossier (sys.path.append('detr'))."""
    upt_dir = os.path.abspath(upt_dir)
    sys.path.insert(0, upt_dir)
    os.chdir(upt_dir)
    from upt import build_detector
    with open(os.path.join(upt_dir, "hicodet", "instances_test2015.json")) as f:
        meta = json.load(f)
    object_to_verb = [[] for _ in range(len(meta["objects"]))]
    for _, obj, verb in meta["correspondence"]:
        object_to_verb[obj].append(verb)
    args = argparse.Namespace(
        backbone="resnet50", dilation=False, position_embedding="sine", repr_dim=512, hidden_dim=256,
        enc_layers=6, dec_layers=6, dim_feedforward=2048, dropout=0.1, nheads=8, num_queries=100,
        pre_norm=False, aux_loss=True, set_cost_class=1, set_cost_bbox=5, set_cost_giou=2, bbox_loss_coef=5,
        giou_loss_coef=2, eos_coef=0.1, alpha=0.5, gamma=0.2, lr_backbone=1e-5, masks=False, dataset="hicodet",
        human_idx=0, device="cpu", pretrained="", box_score_thresh=0.2, fg_iou_thresh=0.5, min_instances=3,
        max_instances=15, num_classes=N_VERBS)
    upt = build_detector(args, object_to_verb)
    # poids tiers : tenseurs uniquement (weights_only), pas de code arbitraire
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    upt.load_state_dict(checkpoint["model_state_dict"])
    return upt.eval(), meta["verbs"]


def extract(args):
    from PIL import Image
    import torchvision.transforms.functional as TF

    torch.set_num_threads(args.threads)
    with open(os.path.join(DATA, "annotations_v2.json")) as f:
        ids = sorted(k for k, a in json.load(f)["images"].items() if a["statut"] == "annotee")
    if args.limit:
        ids = ids[:args.limit]
    out_path = os.path.abspath(args.out)
    images_dir = os.path.join(DATA, "raw_images")
    results, verbs = {}, None
    if os.path.exists(out_path):
        saved = torch.load(out_path, weights_only=False)
        results, verbs = saved["results"], saved["verbs"]
    upt, verbs = build_upt(args.upt_dir, args.weights)

    start, done = time.time(), 0
    for n, image_id in enumerate(ids):
        if image_id in results:
            continue
        image = Image.open(os.path.join(images_dir, f"{image_id}.jpg")).convert("RGB")
        tensor = TF.normalize(TF.to_tensor(resize_like_detr(image)), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        with torch.no_grad():
            det = upt([tensor])[0]
        h, w = det["size"].tolist()
        boxes = det["boxes"] / torch.tensor([w, h, w, h])
        keep = torch.tensor([int(o) in HICO_OBJECTS for o in det["objects"]], dtype=torch.bool)
        pairing, labels, scores, objects = (det["pairing"][:, keep], det["labels"][keep], det["scores"][keep],
                                            det["objects"][keep])
        hum = sorted(set(pairing[0].tolist()))
        obj = sorted(set(pairing[1].tolist()))
        obj_class = {}
        for o, c in zip(pairing[1].tolist(), objects.tolist()):
            obj_class[o] = c
        S = torch.zeros(len(hum), len(obj), N_VERBS)
        for k in range(pairing.shape[1]):
            i, j = hum.index(int(pairing[0, k])), obj.index(int(pairing[1, k]))
            S[i, j, int(labels[k])] = max(float(S[i, j, int(labels[k])]), float(scores[k]))
        # un même objet (indice de boîte) n'a qu'une classe ; les paires avec une autre classe d'objet sont absentes
        results[image_id] = {
            "h_boxes": boxes[hum], "o_boxes": boxes[obj], "o_hico": torch.tensor([obj_class[o] for o in obj]),
            "verb_scores": S, "size": image.size}
        done += 1
        if done % 25 == 0:
            torch.save({"verbs": verbs, "results": results}, out_path)
            print(f"{len(results)}/{len(ids)} images, {(time.time() - start) / done:.1f} s/image", flush=True)
    torch.save({"verbs": verbs, "results": results}, out_path)
    print(f"{len(results)} images -> {out_path} ({os.path.getsize(out_path) / 1e6:.0f} Mo)")


# ------------------------------------------------------------------------------------------------ évaluation

def class_scores(S, o_hico, verbs, mapping):
    """
    S [n_h, n_o, 117] -> (s_using, s_passif) [n_h * n_o] : pour chaque paire, meilleur score parmi les verbes
    de la classe pour le type de son objet (ordre des paires k = i * n_o + j, comme dans nos caches).
    """
    masks = {}
    for cls in ("using", "passif"):
        m = torch.zeros(len(o_hico), len(verbs), dtype=torch.bool)
        for j, o in enumerate(o_hico.tolist()):
            for v in mapping[cls][HICO_OBJECTS[o]]:
                m[j, verbs.index(v)] = True
        masks[cls] = m
    return [(S * masks[c][None]).amax(dim=2).reshape(-1) for c in ("using", "passif")]


def evaluate(args):
    import numpy as np
    from pair_utils import too_small
    from train_v2 import V2_CONFIG, load_v2, match_relations, metrics_v2, predict_v2

    with open(args.mapping) as f:
        mapping = json.load(f)
    saved = torch.load(OUTPUTS, weights_only=False)
    verbs, results = saved["verbs"], saved["results"]
    records = load_v2(V2_CONFIG)

    recs = []
    for rec in records:
        up = results.get(rec["image_id"])
        syn = dict(rec)
        if up is None or len(up["h_boxes"]) == 0 or len(up["o_boxes"]) == 0:
            syn.update(has_pairs=False, h_boxes=torch.zeros(0, 4), o_boxes=torch.zeros(0, 4),
                       o_labels=torch.zeros(0, dtype=torch.long), s_using=None)
        else:
            n_o = len(up["o_boxes"])
            syn.update(has_pairs=True, h_boxes=up["h_boxes"], o_boxes=up["o_boxes"],
                       o_labels=torch.tensor([TO_OUR_LABEL[o] for o in up["o_hico"].tolist()]))
            syn["s_using"], syn["s_passif"] = class_scores(up["verb_scores"], up["o_hico"], verbs, mapping)
            syn["pair_small"] = too_small(up["h_boxes"].repeat_interleave(n_o, dim=0),
                                          up["o_boxes"].repeat(len(up["h_boxes"]), 1), up["size"],
                                          V2_CONFIG["min_person_px"], V2_CONFIG["min_object_px"])
        syn["rel_idx"] = match_relations(syn)
        recs.append(syn)

    def run(tau):
        # not concerned = tau constant : la paire est using / passif si l'un des scores dépasse tau
        probs_of = lambda r: torch.stack([torch.full_like(r["s_using"], tau), r["s_using"], r["s_passif"]], dim=1)  # noqa: E731
        p = predict_v2(None, recs, probs_of=probs_of)
        return metrics_v2(p), metrics_v2({**p, "rows": p["rows_raw"]}), p

    taus = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    sweep = {}
    for tau in taus:
        m, m_raw, _ = run(tau)
        sweep[tau] = {"avec_nms": m, "sans_nms": m_raw}
        print(f"tau {tau:4.2f}  F1 {m['F1_rel_global']:.3f}  précision {m['precision_global']:.3f}  "
              f"rappel {m['rappel_global']:.3f}  (sans NMS F1 {m_raw['F1_rel_global']:.3f})", flush=True)
    best = max(taus, key=lambda t: sweep[t]["avec_nms"]["F1_rel_global"])
    _, _, p = run(best)
    out_dir = os.path.join(RESULTS, args.nom)
    os.makedirs(out_dir, exist_ok=True)
    import pandas as pd
    pd.DataFrame(p["relations"]).to_csv(os.path.join(out_dir, "relations.csv"), index=False)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({"mapping": mapping, "n_images": len(recs), "meilleur_seuil": best,
                   "seuils": {str(t): v for t, v in sweep.items()}}, f, indent=1, ensure_ascii=False)
    print(f"meilleur seuil (F1 relations) : {best} -> {out_dir}")


def compare(args):
    """Tableau comparatif (results/v2/baseline_upt/README.md) à partir des fichiers de résultats."""
    res = os.path.join(REPO_ROOT, "mask-r-cnn", "results", "v2")
    cv = {n: json.load(open(os.path.join(res, "cv", n, "summary.json")))
          for n in ("geometrie_seule", "baseline", "masques_pose")}
    seuils = json.load(open(os.path.join(res, "cv", "masques_pose_probas", "seuils.json")))
    simples = json.load(open(os.path.join(res, "baselines_simples", "summary.json")))
    upt = {n: json.load(open(os.path.join(RESULTS, n, "summary.json")))
           for n in ("principal", "using_strict", "passif_restreint")}
    cols = [("F1 relations", "F1_rel_global"), ("vélo", "F1_rel_velo"), ("skateboard", "F1_rel_skate"),
            ("F1 using", "using_f1_global"), ("F1 passif", "passif_f1_global"), ("précision", "precision_global"),
            ("rappel", "rappel_global"), ("exactitude détectées", "acc_detectees_global"),
            ("détection", "couverture_global")]
    pct = lambda x: f"{100 * x:.1f}"  # noqa: E731
    lines = ["| | " + " | ".join(c for c, _ in cols) + " |", "|---|" + "---|" * len(cols)]

    def cv_row(label, s):  # moyenne ± écart-type entre répétitions de la validation croisée
        lines.append(f"| {label} | " + " | ".join(f"{pct(s['mean'][k])} ± {100 * s['std'][k]:.1f}" for _, k in cols) + " |")

    def single_row(label, m):
        lines.append(f"| {label} | " + " | ".join(pct(m[k]) for _, k in cols) + " |")

    single_row("Toutes les paires détectées en *using* (sans apprentissage)", simples["toutes_using"])
    single_row("*Using* si les boîtes se recouvrent (sans apprentissage)", simples["recouvrement"])
    cv_row("Tête sur la géométrie des boîtes seule (validation croisée)", cv["geometrie_seule"])
    cv_row("Tête de base : image + géométrie (validation croisée)", cv["baseline"])
    cv_row("**Notre tête + masques + pose (validation croisée)**", cv["masques_pose"])
    best = seuils["meilleur_seuil"]
    cv_row(f"Notre tête + masques + pose, seuil réglé ({best.replace('.', ',')})", seuils["seuils"][best])
    s = upt["principal"]
    single_row("UPT, référence externe, seuil par défaut (0,2)", s["seuils"]["0.2"]["avec_nms"])
    single_row(f"UPT, référence externe, meilleur seuil ({str(s['meilleur_seuil']).replace('.', ',')})",
               s["seuils"][str(s["meilleur_seuil"])]["avec_nms"])
    sens = ["| Variante de la table verbes → classes | F1 à 0,2 | F1 au meilleur seuil | meilleur seuil |", "|---|---|---|---|"]
    for label, name in (("principale (`configs/upt_verbes.json`)", "principal"),
                        ("using strict : ride, sit_on, straddle, stand_on", "using_strict"),
                        ("passif restreint : carry, hold, push, walk, pick_up", "passif_restreint")):
        s = upt[name]
        sens.append(f"| {label} | {pct(s['seuils']['0.2']['avec_nms']['F1_rel_global'])} | "
                    f"{pct(s['seuils'][str(s['meilleur_seuil'])]['avec_nms']['F1_rel_global'])} | {s['meilleur_seuil']} |")
    sweep = ["| seuil sur le score d'UPT | F1 relations | précision | rappel |", "|---|---|---|---|"]
    for t, v in upt["principal"]["seuils"].items():
        m = v["avec_nms"]
        sweep.append(f"| {t} | {pct(m['F1_rel_global'])} | {pct(m['precision_global'])} | {pct(m['rappel_global'])} |")
    text = "\n".join(["# Baselines et référence externe (UPT)", "",
                      "Généré par `python mask-r-cnn/baseline_upt.py compare`. Mêmes images (988), même appariement, mêmes",
                      "seuils de taille et même suppression des doublons pour toutes les lignes. En %, moyenne ± écart-type entre",
                      "répétitions pour les modèles entraînés (validation croisée), valeur unique pour les lignes sans",
                      "entraînement. Les seuils réglés le sont sur les prédictions d'évaluation elles-mêmes (favorable aux deux).",
                      "", *lines, "", "## Sensibilité à la table de correspondance", "", *sens, "",
                      "## Balayage du seuil (table principale)", "", *sweep, ""])
    with open(os.path.join(RESULTS, "README.md"), "w") as f:
        f.write(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--upt-dir", required=True)
    e.add_argument("--weights", required=True)
    e.add_argument("--out", default=OUTPUTS)
    e.add_argument("--threads", type=int, default=os.cpu_count())
    e.add_argument("--limit", type=int, default=0, help="seulement les N premières images (test)")
    v = sub.add_parser("eval")
    v.add_argument("--mapping", default=VERB_CONFIG)
    v.add_argument("--nom", default="principal", help="sous-dossier de results/v2/baseline_upt/")
    sub.add_parser("compare")
    args = parser.parse_args()
    {"extract": extract, "eval": evaluate, "compare": compare}[args.cmd](args)


if __name__ == "__main__":
    main()
