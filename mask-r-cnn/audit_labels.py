"""
Audit des annotations par validation croisée.

Chaque image est prédite par une tête HOI entraînée sur les 4 autres blocs (validation croisée stratifiée
en 5 blocs) : le modèle ne l'a jamais vue. On liste ensuite :
  - les images où le modèle contredit le label annoté avec une forte confiance (candidates à la relecture) ;
  - les images où la paire annotée n'est pas retrouvée parmi les détections de Mask R-CNN
    (objet non détecté, ou boîtes annotées qui ne correspondent pas à une détection).

Sorties :
  - mask-r-cnn/results/audit/audit_labels.csv : une ligne par image, triée par suspicion décroissante ;
  - outputs/audit/*.jpg : planches visuelles des cas les plus suspects (non versionnées : images COCO
    sous des licences variées).

Usage (depuis la racine du repo, après cache_features.py) :
    python mask-r-cnn/audit_labels.py
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict

import pandas as pd
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inference import _font  # noqa: E402
from train_head import DEFAULT_CONFIG, REPO_ROOT, fit, head_forward, prepare, stratified_split  # noqa: E402

LABELS = {1: "using", 2: "passif"}
OBJECTS = {2: "velo", 41: "skate"}


def stratified_folds(records, k, seed):
    groups = defaultdict(list)
    for i, rec in enumerate(records):
        groups[(rec['object_type'], rec['hoi_label'])].append(i)
    rng = random.Random(seed)
    folds = [[] for _ in range(k)]
    for key in sorted(groups):
        idx = groups[key]
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            folds[j % k].append(i)
    return folds


def contact_sheet(rows, data, root_dir, path, title):
    """Planche 4 colonnes : boîtes annotées (bleu : personne, orange : objet) et verdict du modèle."""
    cell_w, cell_h, cols = 400, 330, 4
    n = len(rows)
    sheet = Image.new("RGB", (cols * cell_w, ((n + cols - 1) // cols) * cell_h + 40), "white")
    d = ImageDraw.Draw(sheet)
    d.text((10, 8), title, fill="black", font=_font(20))
    font = _font(13)
    for i, row in enumerate(rows):
        img = Image.open(os.path.join(root_dir, data[row['image_id']]['chemin_image'])).convert("RGB")
        w, h = img.size
        di = ImageDraw.Draw(img)
        for box, color in ((row['gt_person'], (31, 119, 180)), (row['gt_object'], (255, 127, 14))):
            di.rectangle([box[0] * w, box[1] * h, box[2] * w, box[3] * h], outline=color, width=4)
        img.thumbnail((cell_w - 10, cell_h - 50))
        x, y = (i % cols) * cell_w + 5, (i // cols) * cell_h + 40
        sheet.paste(img, (x, y))
        d.text((x, y + img.height + 2), f"{row['image_id']}  annoté : {row['label']}", fill="black", font=font)
        d.text((x, y + img.height + 18), row['verdict'], fill=(180, 0, 0), font=font)
    sheet.save(path, quality=85)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=30, help="la meilleure epoch arrive avant 15 sur la baseline")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-sheet", type=int, default=24, help="nombre d'images par planche")
    args = parser.parse_args()

    config = dict(DEFAULT_CONFIG, num_epochs=args.epochs, seed=args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    records = prepare(torch.load(os.path.join(REPO_ROOT, config['cache_file']))['records'])
    with open(os.path.join(REPO_ROOT, "data", "dataset.json")) as f:
        data = json.load(f)

    rows = []
    for k, fold in enumerate(stratified_folds(records, args.folds, args.seed)):
        held_out = set(fold)
        rest = [r for i, r in enumerate(records) if i not in held_out]
        # 85 / 15 sur les blocs restants : la validation sert à choisir l'epoch
        train, val, _ = stratified_split(rest, [0.85, 0.15, 0.0], args.seed + k)
        head, best, _ = fit(train, val, config, verbose=False)
        head.eval()
        print(f"bloc {k + 1}/{args.folds} : {len(train)} train / {len(val)} val / {len(fold)} audit "
              f"(epoch {best['epoch']}, F1 TP val {best['TP_f1_global']:.3f})")
        with torch.no_grad():
            for i in fold:
                rec = records[i]
                row = {'image_id': rec['image_id'], 'objet': OBJECTS[rec['object_type']],
                       'label': LABELS[rec['hoi_label']],
                       'gt_person': rec['gt_boxes'][0].tolist(), 'gt_object': rec['gt_boxes'][1].tolist(),
                       'paire_trouvee': rec['gt_idx'] != -1,
                       'p_not_concerned': None, 'p_using': None, 'p_passif': None,
                       'prediction': None, 'suspicion': None}
                if rec['gt_idx'] != -1:
                    probs = torch.softmax(head_forward(head, rec), dim=1)[rec['gt_idx']].tolist()
                    pred = max(range(3), key=lambda c: probs[c])
                    row.update(p_not_concerned=probs[0], p_using=probs[1], p_passif=probs[2],
                               prediction=["not concerned", "using", "passif"][pred],
                               suspicion=1 - probs[rec['hoi_label']])
                rows.append(row)

    df = pd.DataFrame(rows).sort_values('suspicion', ascending=False, na_position='last')
    out_dir = os.path.join(REPO_ROOT, "mask-r-cnn", "results", "audit")
    os.makedirs(out_dir, exist_ok=True)
    df.drop(columns=['gt_person', 'gt_object']).round(3).to_csv(os.path.join(out_dir, "audit_labels.csv"), index=False)

    found = df[df['paire_trouvee']]
    conflicts = found[(found['prediction'] != found['label']) & (found['prediction'] != "not concerned")
                      & (found['suspicion'] > 0.7)]
    print(f"\n{len(df)} images auditées, paire annotée retrouvée pour {len(found)}")
    print(f"désaccords forts (le modèle prédit l'autre interaction avec plus de 70 % de confiance) : {len(conflicts)}")
    print(conflicts.groupby(['objet', 'label']).size().to_string())
    print(f"paires annotées non retrouvées : {(~df['paire_trouvee']).sum()}")

    sheet_dir = os.path.join(REPO_ROOT, "outputs", "audit")
    os.makedirs(sheet_dir, exist_ok=True)
    for objet in ("velo", "skate"):
        sel = conflicts[conflicts['objet'] == objet].head(args.n_sheet).copy()
        sel['verdict'] = [f"modèle : {r.prediction} ({1 - r.suspicion:.0%} pour le label)" for r in sel.itertuples()]
        if len(sel):
            contact_sheet(sel.to_dict('records'), data, os.path.join(REPO_ROOT, "data"),
                          os.path.join(sheet_dir, f"desaccords_{objet}.jpg"),
                          f"Désaccords forts modèle / annotation — {objet} ({len(sel)} premiers)")
    missing = df[~df['paire_trouvee']].head(args.n_sheet).copy()
    missing['verdict'] = "paire annotée non retrouvée"
    if len(missing):
        contact_sheet(missing.to_dict('records'), data, os.path.join(REPO_ROOT, "data"),
                      os.path.join(sheet_dir, "paires_non_trouvees.jpg"), "Paires annotées non retrouvées")
    print(f"CSV : {os.path.relpath(out_dir, REPO_ROOT)}/audit_labels.csv ; planches : outputs/audit/")


if __name__ == "__main__":
    main()
