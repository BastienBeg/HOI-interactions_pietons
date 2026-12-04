"""
Entraînement et évaluation sur le dataset v2 (toutes les relations de chaque image, cf. docs/guide_annotation.md).

Cibles : chaque paire (personne, objet) détectée par Mask R-CNN est appariée aux relations annotées (IoU > 0,5
sur la personne et sur l'objet). Une paire appariée reçoit la classe de sa relation (label fin regroupé en
using / passif) ; une relation `incertain` est ignorée dans la loss ; toutes les autres paires sont not concerned.
Les relations et les paires trop petites pour juger (personne < 50 px de haut, objet < 20 px) sont ignorées :
ni exemple d'entraînement, ni erreur à l'évaluation (seuils min_person_px / min_object_px).

Évaluation par relation (et non plus par image) :
  - une relation annotée est correcte si sa paire est détectée et classée dans la bonne classe ;
  - une paire prédite using ou passif qui ne correspond à aucune relation annotée est un faux positif ;
  - précision, rappel et F1 par classe (using, passif), F1 macro (critère de choix de l'epoch) ;
  - exactitude sur les relations détectées (équivalent de la méthode BP de la v1) et couverture de la détection.
Les paires en double (même personne ou même objet détectés deux fois) sont supprimées avant l'évaluation
(pair_nms) ; les métriques sans cette suppression sont aussi enregistrées (clé « sans_nms »).

Protocole : validation croisée stratifiée en 5 blocs sur les images (comme cv_eval.py), chaque image est
prédite une fois par un modèle qui ne l'a pas vue.

Usage (depuis la racine du repo, après cache_v2.py) :
    python mask-r-cnn/train_v2.py                                          # baseline
    python mask-r-cnn/train_v2.py --config mask-r-cnn/configs/a3/masques.json
    python mask-r-cnn/train_v2.py --config ... --rep 1                     # une seule répétition (parallélisation)
    python mask-r-cnn/train_v2.py --compare                                # tableau comparatif
    python mask-r-cnn/train_v2.py --final --config mask-r-cnn/configs/a3/masques_pose.json \\
        --exclude mask-r-cnn/configs/demo_images.json                      # modèle final -> model/hoi_head_v2.pth
Sorties : mask-r-cnn/results/v2/cv/<nom>/ (summary.json, relations.csv : probabilités de chaque relation).
"""
import argparse
import glob
import json
import os
import random
import statistics
import sys
from collections import Counter

import numpy as np
import pandas as pd
import torch
from torchvision.ops import box_iou

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pair_utils import PAIR_NMS_OVERLAP, pair_nms, too_small  # noqa: E402
from train_head import (DEFAULT_CONFIG, REPO_ROOT, fit, head_forward, stratified_folds,  # noqa: E402
                        stratified_split)

OUT_ROOT = os.path.join(REPO_ROOT, "mask-r-cnn", "results", "v2", "cv")
IGNORE = -100
# Regroupement des labels fins en classes d'entraînement (0 not concerned, 1 using, 2 passif)
MAPPING = {"sur_mouvement": 1, "sur_arret": 1, "tient": 2, "proche": 2, "incertain": IGNORE}
# Seuils de taille (pixels de l'image d'origine) : en dessous, même l'annotateur ne peut pas juger
# l'interaction (52 % des relations avec une personne de moins de 50 px étaient annotées `incertain`).
# Ces relations et paires sont ignorées : ni exemple d'entraînement, ni erreur à l'évaluation.
# 50 px de haut est aussi le seuil du sous-ensemble « reasonable » du benchmark piétons Caltech.
V2_CONFIG = dict(DEFAULT_CONFIG, cache_file="data/cache/features_v2.pt", mapping=MAPPING,
                 min_person_px=50, min_object_px=20)
OBJECTS = {2: "velo", 41: "skate"}


# ----------------------------------------------------------------------------- données

def match_relations(rec):
    """Indice de la paire détectée de chaque relation (-1 si non détectée), sans réutiliser une paire."""
    n_h, n_o = len(rec['h_boxes']), len(rec['o_boxes'])
    out = [-1] * len(rec['relations'])
    if n_h == 0 or n_o == 0 or not rec['relations']:
        return out
    gt_h = torch.tensor([r['h_box'] for r in rec['relations']])
    gt_o = torch.tensor([r['o_box'] for r in rec['relations']])
    iou_h, iou_o = box_iou(gt_h, rec['h_boxes']), box_iou(gt_o, rec['o_boxes'])  # [R, N_h], [R, N_o]
    cands = []
    for r in range(len(rec['relations'])):
        for i in range(n_h):
            for j in range(n_o):
                if iou_h[r, i] > 0.5 and iou_o[r, j] > 0.5 and rec['o_labels'][j] == rec['relations'][r]['o_label']:
                    cands.append((float(iou_h[r, i] + iou_o[r, j]), r, i * n_o + j))
    used = set()
    for _, r, k in sorted(cands, reverse=True):
        if out[r] == -1 and k not in used:
            out[r] = k
            used.add(k)
    return out


def load_v2(config):
    records = torch.load(os.path.join(REPO_ROOT, config['cache_file']))['records']
    with open(os.path.join(REPO_ROOT, "data", "coco_subset.json")) as f:
        sizes = {k: (v['largeur'], v['hauteur']) for k, v in json.load(f).items()}
    mapping = config['mapping']
    for rec in records:
        size = sizes[rec['image_id']]
        rec['has_pairs'] = len(rec['h_boxes']) > 0 and len(rec['o_boxes']) > 0
        rec['rel_idx'] = match_relations(rec)
        rec['rel_small'] = [bool(too_small(torch.tensor(r['h_box']), torch.tensor(r['o_box']), size,
                                       config['min_person_px'], config['min_object_px']))
                            for r in rec['relations']]
        rec['rel_class'] = [IGNORE if small else mapping[r['label']]
                            for r, small in zip(rec['relations'], rec['rel_small'])]
        n_o = len(rec['o_boxes'])
        rec['pair_small'] = too_small(rec['h_boxes'].repeat_interleave(n_o, dim=0),
                                      rec['o_boxes'].repeat(len(rec['h_boxes']), 1), size,
                                      config['min_person_px'], config['min_object_px'])
        targets = torch.zeros(len(rec['h_boxes']) * n_o, dtype=torch.long)
        targets[rec['pair_small']] = IGNORE
        for k, c in zip(rec['rel_idx'], rec['rel_class']):
            if k != -1:
                targets[k] = c
        rec['targets'] = targets
        # clés de stratification des blocs : objet majoritaire, présence d'une relation passif
        objs = Counter(r['o_label'] for r in rec['relations'])
        rec['object_type'] = objs.most_common(1)[0][0] if objs else 0
        rec['hoi_label'] = 2 if 2 in rec['rel_class'] else (1 if 1 in rec['rel_class'] else 0)
    return records


def targets_v2(rec):
    return rec['targets']


# ----------------------------------------------------------------------------- évaluation

@torch.no_grad()
def predict_v2(head, records, criterion=None, probs_of=None):
    """
    Lignes d'évaluation : une par relation annotée (gt = 1 ou 2, pred = classe de sa paire ou 0 si non détectée)
    et une par paire non appariée prédite using / passif (gt = 0, faux positif). Plus le détail des relations.
    probs_of(rec) -> [N_paires, 3] permet d'évaluer un autre modèle que la tête HOI (baseline_upt.py) : la
    classe prédite est l'argmax de ces valeurs, et head peut alors être None.
    """
    if head is not None:
        head.eval()
    rows, rows_raw, rels, losses = [], [], [], []
    for rec in records:
        probs = None
        if rec['has_pairs']:
            if probs_of is not None:
                probs = probs_of(rec)
            else:
                logits = head_forward(head, rec)
                if criterion is not None and (rec['targets'] != IGNORE).any():
                    losses.append(criterion(logits, rec['targets']).item())
                probs = torch.softmax(logits, dim=1)
            pred_raw = probs.argmax(dim=1)
            pred = pair_nms(rec['h_boxes'], rec['o_boxes'], probs, pred_raw)
        matched = set(k for k in rec['rel_idx'] if k != -1)
        start = len(rels)
        for r, k, c in zip(rec['relations'], rec['rel_idx'], rec['rel_class']):
            p = probs[k].tolist() if k != -1 else [None] * 3
            rels.append({'image_id': rec['image_id'], 'personne': r['personne'], 'objet': r['objet'],
                         'objet_type': OBJECTS[r['o_label']], 'label_fin': r['label'], 'classe': c,
                         'trop_petite': rec['rel_small'][len(rels) - start],
                         'detectee': k != -1, 'p_not_concerned': p[0], 'p_using': p[1], 'p_passif': p[2]})
            if c != IGNORE:
                rows.append((r['o_label'], c, int(pred[k]) if k != -1 else 0, k != -1))
                rows_raw.append((r['o_label'], c, int(pred_raw[k]) if k != -1 else 0, k != -1))
        if probs is not None:
            obj_of_pair = rec['o_labels'].repeat(len(rec['h_boxes']))
            for k in range(len(pred)):
                if k not in matched and not rec['pair_small'][k]:
                    if pred[k] != 0:
                        rows.append((int(obj_of_pair[k]), 0, int(pred[k]), True))
                    if pred_raw[k] != 0:
                        rows_raw.append((int(obj_of_pair[k]), 0, int(pred_raw[k]), True))
    return {'rows': rows, 'rows_raw': rows_raw, 'relations': rels, 'losses': losses}


def metrics_v2(p):
    rows = np.array(p['rows'], dtype=int).reshape(-1, 4)
    out = {'n_relations': int((rows[:, 1] > 0).sum())}
    if p['losses']:
        out['loss'] = float(np.mean(p['losses']))
    for subset, mask in (('global', np.ones(len(rows), dtype=bool)), ('velo', rows[:, 0] == 2),
                         ('skate', rows[:, 0] == 41)):
        r = rows[mask]
        cm = np.zeros((3, 3), dtype=int)
        np.add.at(cm, (r[:, 1], r[:, 2]), 1)
        f1s = []
        for c, name in ((1, 'using'), (2, 'passif')):
            tp, fp, fn = cm[c, c], cm[:, c].sum() - cm[c, c], cm[c, :].sum() - cm[c, c]
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec_ = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * prec * rec_ / (prec + rec_) if prec + rec_ else 0.0
            out.update({f'{name}_precision_{subset}': float(prec), f'{name}_rappel_{subset}': float(rec_),
                        f'{name}_f1_{subset}': float(f1)})
            f1s.append(f1)
        out[f'F1_rel_{subset}'] = float(np.mean(f1s))
        gt_rel = r[:, 1] > 0
        detected = gt_rel & (r[:, 3] == 1)
        out[f'rappel_{subset}'] = float((r[gt_rel, 2] == r[gt_rel, 1]).mean()) if gt_rel.any() else 0.0
        pred_rel = r[:, 2] > 0
        out[f'precision_{subset}'] = float((r[pred_rel, 2] == r[pred_rel, 1]).mean()) if pred_rel.any() else 0.0
        out[f'acc_detectees_{subset}'] = float((r[detected, 2] == r[detected, 1]).mean()) if detected.any() else 0.0
        out[f'couverture_{subset}'] = float(detected.sum() / gt_rel.sum()) if gt_rel.any() else 0.0
        out[f'cm_{subset}'] = cm.tolist()
    return out


def evaluate_v2(head, records, criterion=None):
    return metrics_v2(predict_v2(head, records, criterion))


# ----------------------------------------------------------------------------- validation croisée

KEYS = ["F1_rel_global", "F1_rel_velo", "F1_rel_skate", "rappel_global", "precision_global",
        "acc_detectees_global", "acc_detectees_velo", "acc_detectees_skate", "using_f1_global", "passif_f1_global",
        "couverture_global"]


def run(overrides, name, reps, folds, epochs):  # noqa: C901
    """Entraîne et évalue les répétitions `reps` ; chaque répétition est enregistrée à part (rep{r}.json / .csv)."""
    config = dict(V2_CONFIG, **overrides, num_epochs=epochs)
    records = load_v2(config)
    out_dir = os.path.join(OUT_ROOT, name)
    os.makedirs(out_dir, exist_ok=True)
    for rep in reps:
        rows, rows_raw, rel_rows, best_epochs, saved_probs = [], [], [], [], {}
        for k, fold in enumerate(stratified_folds(records, folds, seed=100 + rep)):
            print(f"[{name}] répétition {rep}, bloc {k + 1}/{folds}", flush=True)
            held_out = set(fold)
            rest = [r for i, r in enumerate(records) if i not in held_out]
            train, val, _ = stratified_split(rest, [0.85, 0.15, 0.0], seed=10 * rep + k)
            random.seed(1000 * rep + k)
            torch.manual_seed(1000 * rep + k)
            head, best, _ = fit(train, val, config, verbose=True, targets_fn=targets_v2, eval_fn=evaluate_v2,
                                select="F1_rel_global", log_prefixes=('F1_rel', 'rappel', 'precision'))
            best_epochs.append(best['epoch'])
            def probs_of(rec, head=head):  # mêmes probabilités que predict_v2, gardées pour régler le seuil
                with torch.no_grad():
                    pr = torch.softmax(head_forward(head, rec), dim=1)
                saved_probs[rec['image_id']] = pr
                return pr
            p = predict_v2(head, [records[i] for i in fold], probs_of=probs_of)
            rows += p['rows']
            rows_raw += p['rows_raw']
            rel_rows += [dict(r, repetition=rep) for r in p['relations']]
        m = metrics_v2({'rows': rows, 'losses': []})
        m['sans_nms'] = {k: v for k, v in metrics_v2({'rows': rows_raw, 'losses': []}).items() if k in KEYS}
        m['best_epochs'] = best_epochs
        print(f"[{name}] répétition {rep} : F1 rel {m['F1_rel_global']:.3f} "
              f"(vélo {m['F1_rel_velo']:.3f}, skate {m['F1_rel_skate']:.3f})  rappel {m['rappel_global']:.3f}  "
              f"précision {m['precision_global']:.3f}  acc. détectées {m['acc_detectees_global']:.3f}  "
              f"sans NMS F1 {m['sans_nms']['F1_rel_global']:.3f}  (epochs {best_epochs})", flush=True)
        with open(os.path.join(out_dir, f"rep{rep}.json"), "w") as f:
            json.dump({'overrides': overrides, 'threads': torch.get_num_threads(), 'folds': folds,
                       'num_epochs': epochs, 'n_images': len(records), 'metrics': m}, f, indent=2)
        pd.DataFrame(rel_rows).round(4).to_csv(os.path.join(out_dir, f"rep{rep}.csv"), index=False)
        torch.save(saved_probs, os.path.join(out_dir, f"probs_rep{rep}.pt"))
    merge(name)


def train_final(overrides, exclude, epochs, seed, weights_out):
    """
    Modèle final : entraîné sur toutes les images annotées sauf `exclude` (images de démonstration).
    85 % pour l'entraînement, 15 % pour choisir l'epoch (F1 relations). Enregistre les poids et, à côté,
    la configuration de la tête et des post-traitements (lue par inference.load_model).
    Les métriques enregistrées sont celles de validation, utilisées pour choisir l'epoch : elles sont
    optimistes. L'estimation de performance à citer est celle de la validation croisée (run).
    """
    config = dict(V2_CONFIG, **overrides, num_epochs=epochs)
    records = load_v2(config)
    demo = [r for r in records if r['image_id'] in exclude]
    records = [r for r in records if r['image_id'] not in exclude]
    random.seed(seed)
    torch.manual_seed(seed)
    train, val, _ = stratified_split(records, [0.85, 0.15, 0.0], seed)
    print(f"{len(train)} images d'entraînement, {len(val)} de validation, {len(demo)} de démonstration (exclues)")
    head, best, history = fit(train, val, config, verbose=True, targets_fn=targets_v2, eval_fn=evaluate_v2,
                              select="F1_rel_global", log_prefixes=('F1_rel', 'rappel', 'precision'))
    out_dir = os.path.join(REPO_ROOT, "mask-r-cnn", "results", "v2", "final")
    os.makedirs(out_dir, exist_ok=True)
    weights_path = os.path.join(REPO_ROOT, weights_out)
    os.makedirs(os.path.dirname(weights_path), exist_ok=True)
    torch.save(head.state_dict(), weights_path)
    model_config = {
        'dropout': config['dropout'], 'use_union': config['use_union'], 'use_masks': config['use_masks'],
        'use_pose': config['use_pose'], 'min_person_px': config['min_person_px'],
        'min_object_px': config['min_object_px'], 'pair_nms_overlap': PAIR_NMS_OVERLAP, 'score_thresh': 0.5,
        'classes': ['not concerned', 'using', 'passif'], 'class_mapping': MAPPING,
        'entrainement': {'seed': seed, 'epoch': best['epoch'], 'epochs_max': epochs, 'n_train': len(train),
                         'n_val': len(val), 'n_exclues_demo': len(demo), 'threads': torch.get_num_threads(),
                         'cache': config['cache_file']}}
    with open(os.path.splitext(weights_path)[0] + ".json", "w") as f:
        json.dump(model_config, f, indent=2, ensure_ascii=False)
    pd.DataFrame(history).to_csv(os.path.join(out_dir, "training_metrics.csv"), index=False)
    summary = {'config': model_config, 'val_epoch_choisie': best,
               'note': "métriques de validation, optimistes (elles servent à choisir l'epoch)"}
    if demo:
        summary['images_demo'] = evaluate_v2(head, demo)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"epoch retenue {best['epoch']} : F1 relations val {best['F1_rel_global']:.3f}  -> {weights_out}")


def sweep(name, taus=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
    """
    Règle le seuil de « not concerned » comme pour la baseline UPT : la paire est using / passif si la plus grande
    des deux probabilités dépasse tau (sinon not concerned). tau est choisi sur les prédictions de validation
    croisée elles-mêmes (donc légèrement optimiste, comme pour UPT). Écrit results/v2/cv/<name>/seuils.json.
    """
    config = dict(V2_CONFIG)
    records = load_v2(config)
    out_dir = os.path.join(OUT_ROOT, name)
    files = sorted(glob.glob(os.path.join(out_dir, "probs_rep*.pt")))
    stored = [torch.load(f) for f in files]
    result = {}
    for tau in (None, *taus):
        per_rep = []
        for probs in stored:
            recs = records  # toutes les images : celles sans paire détectée n'ont pas de probabilités mais comptent
            if tau is None:
                probs_of = lambda r, probs=probs: probs[r['image_id']]  # noqa: E731  (argmax habituel)
            else:
                probs_of = lambda r, probs=probs, tau=tau: torch.cat(  # noqa: E731
                    [torch.full_like(probs[r['image_id']][:, :1], tau), probs[r['image_id']][:, 1:]], dim=1)
            per_rep.append(metrics_v2(predict_v2(None, recs, probs_of=probs_of)))
        if tau is None:  # contrôle : l'argmax doit retrouver les métriques enregistrées par la validation croisée
            for r, m in enumerate(per_rep):
                with open(os.path.join(out_dir, f"rep{r}.json")) as f:
                    ref = json.load(f)['metrics']
                assert abs(m['F1_rel_global'] - ref['F1_rel_global']) < 1e-9, (name, r)
        agg = {k: [m[k] for m in per_rep] for k in KEYS}
        result['argmax' if tau is None else str(tau)] = {
            'mean': {k: statistics.mean(v) for k, v in agg.items()},
            'std': {k: statistics.stdev(v) if len(v) > 1 else 0.0 for k, v in agg.items()}}
        r = result['argmax' if tau is None else str(tau)]['mean']
        print(f"{name} {'argmax' if tau is None else 'tau ' + str(tau):9s} F1 {r['F1_rel_global']:.3f}  "
              f"précision {r['precision_global']:.3f}  rappel {r['rappel_global']:.3f}")
    best = max((k for k in result if k != 'argmax'), key=lambda k: result[k]['mean']['F1_rel_global'])
    with open(os.path.join(out_dir, "seuils.json"), "w") as f:
        json.dump({'repetitions': len(stored), 'meilleur_seuil': best, 'seuils': result}, f, indent=1)
    print(f"meilleur seuil : {best}")


def merge(name):
    """Regroupe les répétitions enregistrées dans summary.json et relations.csv."""
    out_dir = os.path.join(OUT_ROOT, name)
    parts = sorted(glob.glob(os.path.join(out_dir, "rep*.json")))
    runs = [json.load(open(p)) for p in parts]
    per_repeat = [r['metrics'] for r in runs]
    n = len(per_repeat)
    summary = {k: runs[0][k] for k in ('overrides', 'threads', 'folds', 'num_epochs', 'n_images')}
    summary.update({'repeats': n, 'per_repeat': per_repeat,
                    'mean': {k: statistics.mean(m[k] for m in per_repeat) for k in KEYS},
                    'std': {k: statistics.stdev(m[k] for m in per_repeat) if n > 1 else 0.0 for k in KEYS},
                    'mean_sans_nms': {k: statistics.mean(m['sans_nms'][k] for m in per_repeat) for k in KEYS}})
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    pd.concat([pd.read_csv(p.replace(".json", ".csv"), dtype={'image_id': str}) for p in parts]).to_csv(
        os.path.join(out_dir, "relations.csv"), index=False)


def compare():
    cols = [("F1_rel_global", "F1 relations"), ("F1_rel_velo", "F1 vélo"), ("F1_rel_skate", "F1 skate"),
            ("rappel_global", "Rappel"), ("precision_global", "Précision"),
            ("acc_detectees_global", "Acc. relations détectées"), ("passif_f1_global", "F1 passif")]
    base = json.load(open(os.path.join(OUT_ROOT, "baseline", "summary.json")))
    lines = ["# Dataset v2 : comparaison des variantes en validation croisée", "",
             f"Validation croisée en 5 blocs sur les {base['n_images']} images annotées de la v2 "
             f"({base['repeats']} répétition(s), mêmes découpages pour toutes les variantes), en %. "
             "Évaluation par relation : voir `train_v2.py`. Δ F1 : écart apparié à la baseline, en points. "
             "Généré par `train_v2.py --compare`.", "",
             "| Variante | Paramètres | " + " | ".join(c[1] for c in cols) + " | Δ F1 |",
             "|---|---|" + "---|" * (len(cols) + 1)]
    entries = []
    for path in sorted(glob.glob(os.path.join(OUT_ROOT, "*", "summary.json"))):
        s = json.load(open(path))
        d = statistics.mean(100 * (a['F1_rel_global'] - b['F1_rel_global'])
                            for a, b in zip(s['per_repeat'], base['per_repeat']))
        entries.append((os.path.basename(os.path.dirname(path)), s, d))
    entries.sort(key=lambda e: (e[0] != "baseline", -e[2]))
    for name, s, d in entries:
        params = ", ".join(f"{k}={v}" for k, v in s['overrides'].items()) or "—"
        fmt = (lambda k: f"{100 * s['mean'][k]:.1f} ± {100 * s['std'][k]:.1f}") if s['repeats'] > 1 else \
            (lambda k: f"{100 * s['mean'][k]:.1f}")
        lines.append(f"| {name} | {params} | " + " | ".join(fmt(k) for k, _ in cols)
                     + (" | — |" if name == "baseline" else f" | {d:+.1f} |"))
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_ROOT, "README.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="JSON des paramètres qui changent par rapport à la baseline")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--rep", type=int, default=-1, help="seulement cette répétition (pour paralléliser)")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--name", help="nom du dossier de résultats (défaut : nom du fichier --config)")
    parser.add_argument("--sweep", metavar="NOM", help="règle le seuil de not concerned sur les probabilités de NOM")
    parser.add_argument("--final", action="store_true",
                        help="entraîne le modèle final (poids dans --weights-out) au lieu de la validation croisée")
    parser.add_argument("--exclude", help="JSON {\"images\": [...]} : images exclues de l'entraînement final")
    parser.add_argument("--weights-out", default="model/hoi_head_v2.pth")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.final:
        overrides = json.load(open(args.config)) if args.config else {}
        exclude = set(json.load(open(args.exclude))["images"]) if args.exclude else set()
        torch.set_num_threads(args.threads)
        train_final(overrides, exclude, args.epochs, args.seed, args.weights_out)
    elif args.sweep:
        sweep(args.sweep)
    elif args.compare:
        compare()
    else:
        overrides = {}
        if args.config:
            with open(args.config) as f:
                overrides = json.load(f)
        torch.set_num_threads(args.threads)
        name = args.name or (os.path.splitext(os.path.basename(args.config))[0] if args.config else "baseline")
        reps = [args.rep] if args.rep >= 0 else list(range(args.repeats))
        run(overrides, name, reps, args.folds, args.epochs)
