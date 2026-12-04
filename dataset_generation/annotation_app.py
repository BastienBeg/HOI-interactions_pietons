"""
Outil d'annotation v2 : toutes les paires (personne, objet) de chaque image, avec les labels fins du
guide (docs/guide_annotation.md).

Les instances viennent des annotations COCO (data/coco_subset.json, créé par prepare_v2.py).
Pour chaque image, l'outil propose les paires plausibles (boîtes qui se touchent ou proches) ; une paire
manquante peut être ajoutée à la main. Les paires laissées sur « aucune » sont sans relation (not concerned).
Chaque image est enregistrée dès qu'on passe à la suivante, dans data/annotations_v2.json.

Usage (depuis la racine du repo) :
    python dataset_generation/annotation_app.py                    # images v1, les plus suspectes de l'audit d'abord
    python dataset_generation/annotation_app.py --source skipfile  # images écartées en v1
    python dataset_generation/annotation_app.py --controle 100     # réannotation à l'aveugle (mesure de cohérence)
    python dataset_generation/annotation_app.py --liste relecture.csv  # relecture d'une liste d'images (image_id, note)
puis ouvrir http://127.0.0.1:7860
"""
import argparse
import datetime
import json
import math
import os
import random
import sys
import time

import gradio as gr
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO_ROOT, "data")
AUDIT_CSV = os.path.join(REPO_ROOT, "mask-r-cnn", "results", "audit", "audit_labels.csv")

LABELS = [("aucune relation", "aucune"), ("sur l'objet, en mouvement", "sur_mouvement"),
          ("sur l'objet, à l'arrêt", "sur_arret"), ("tient / pousse / porte", "tient"),
          ("proche, sans contact", "proche"), ("incertain", "incertain")]
N_SLOTS = 12
GAP_MAX = 0.5  # distance entre les boîtes / hauteur de la personne (couvre 99,3 % des paires de la v1)
PREFIX = {"person": "P", "bicycle": "V", "skateboard": "S"}
PALETTE = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75),
           (227, 119, 194), (127, 127, 127), (188, 189, 34), (23, 190, 207)]


def font(size):
    try:
        import matplotlib.font_manager as fm
        return ImageFont.truetype(fm.findfont("DejaVu Sans:bold"), size)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()


# ----------------------------------------------------------------------------- données

def load_json(path, default):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return default


def save_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def instances_of(entry):
    """Instances non-foule, numérotées par catégorie (P1, P2..., V1..., S1...)."""
    out, counts = [], {}
    for inst in sorted(entry["instances"], key=lambda i: (i["categorie"] != "person", -i["bbox"][2] * i["bbox"][3])):
        if inst["iscrowd"]:
            continue
        counts[inst["categorie"]] = counts.get(inst["categorie"], 0) + 1
        out.append(dict(inst, nom=f"{PREFIX[inst['categorie']]}{counts[inst['categorie']]}"))
    return out


def gap(p, o):
    px, py, pw, ph = p["bbox"]
    ox, oy, ow, oh = o["bbox"]
    dx = max(0, max(px, ox) - min(px + pw, ox + ow))
    dy = max(0, max(py, oy) - min(py + ph, oy + oh))
    return math.hypot(dx, dy) / ph


def v1_pair(image_id, entry, v1):
    """Identifiants COCO (personne, objet) de la paire annotée en v1, et son label."""
    if image_id not in v1:
        return None
    e, W, H = v1[image_id], entry["largeur"], entry["hauteur"]

    def match(bb, cat):
        cands = [i for i in entry["instances"] if i["categorie"] == cat]
        return min(cands, key=lambda i: sum(abs(a - b) for a, b in zip(
            [i["bbox"][0] / W, i["bbox"][1] / H, i["bbox"][2] / W, i["bbox"][3] / H], bb)))["id"]

    cat = e["type_image"]
    return match(e["masques"]["person"][0]["bbox"], "person"), match(e["masques"][cat][0]["bbox"], cat), e["label"]


def candidate_pairs(insts, saved, hint):
    """Paires à afficher : déjà annotées, puis paire v1, puis paires plausibles par distance croissante."""
    persons = [i for i in insts if i["categorie"] == "person"]
    objects = [i for i in insts if i["categorie"] != "person"]
    pairs = [(p["id"], o["id"]) for p, o in sorted(((p, o) for p in persons for o in objects),
                                                    key=lambda po: gap(*po)) if gap(p, o) <= GAP_MAX]
    first = [(s["personne"], s["objet"]) for s in saved] + ([hint[:2]] if hint else [])
    return list(dict.fromkeys(first + pairs))


# ----------------------------------------------------------------------------- dessin

def draw_all(img, insts):
    img = img.convert("RGB")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    for k, inst in enumerate(insts):
        c = PALETTE[k % len(PALETTE)]
        for poly in inst["polygones"]:
            if len(poly) >= 6:
                d.polygon(poly, fill=c + (70,))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    d = ImageDraw.Draw(img)
    f = font(max(14, img.width // 45))
    for k, inst in enumerate(insts):
        c = PALETTE[k % len(PALETTE)]
        x, y, w, h = inst["bbox"]
        d.rectangle([x, y, x + w, y + h], outline=c, width=3)
        tb = d.textbbox((x + 2, y + 2), inst["nom"], font=f)
        d.rectangle(tb, fill=c)
        d.text((x + 2, y + 2), inst["nom"], fill="white", font=f)
    return img


def draw_pair(img, p, o):
    """Vignette de la paire : union des deux boîtes avec une marge, le reste de l'image assombri."""
    img = img.convert("RGB")
    xs = [p["bbox"][0], o["bbox"][0], p["bbox"][0] + p["bbox"][2], o["bbox"][0] + o["bbox"][2]]
    ys = [p["bbox"][1], o["bbox"][1], p["bbox"][1] + p["bbox"][3], o["bbox"][1] + o["bbox"][3]]
    m = 0.15 * max(max(xs) - min(xs), max(ys) - min(ys))
    box = (max(0, min(xs) - m), max(0, min(ys) - m), min(img.width, max(xs) + m), min(img.height, max(ys) + m))
    dark = Image.blend(img, Image.new("RGB", img.size), 0.55)
    mask = Image.new("L", img.size, 0)
    dm = ImageDraw.Draw(mask)
    for inst in (p, o):
        x, y, w, h = inst["bbox"]
        dm.rectangle([x, y, x + w, y + h], fill=255)
    out = Image.composite(img, dark, mask)
    d = ImageDraw.Draw(out)
    for inst, c in ((p, (31, 119, 180)), (o, (255, 127, 14))):
        x, y, w, h = inst["bbox"]
        d.rectangle([x, y, x + w, y + h], outline=c, width=3)
    out = out.crop(box)
    out.thumbnail((260, 260))
    return out


# ----------------------------------------------------------------------------- application

def build_queue(args, subset, done_main):
    rng = random.Random(args.seed)
    if args.liste:
        ids = pd.read_csv(args.liste, dtype={"image_id": str})["image_id"]
        return [k for k in dict.fromkeys(ids) if k in subset]
    if args.controle:
        ids = sorted(k for k, v in done_main.items() if v["statut"] == "annotee")
        rng.shuffle(ids)
        return ids[:args.controle]
    if args.source in ("v1", "tout"):
        v1_ids = [k for k, v in subset.items() if v["source"] == "v1"]
        if os.path.exists(AUDIT_CSV):  # les plus suspectes d'abord
            audit = pd.read_csv(AUDIT_CSV, dtype={"image_id": str})
            order = {k: i for i, k in enumerate(audit.sort_values("suspicion", ascending=False)["image_id"])}
            v1_ids.sort(key=lambda k: order.get(k, len(order)))
        queue = v1_ids
    else:
        queue = []
    if args.source in ("skipfile", "tout"):
        skip = sorted(k for k, v in subset.items() if v["source"] == "skipfile")
        rng.shuffle(skip)
        queue += skip
    return queue


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["v1", "skipfile", "tout"], default="v1")
    parser.add_argument("--controle", type=int, default=0,
                        help="réannote N images déjà annotées, sans afficher la première annotation")
    parser.add_argument("--liste", help="CSV (colonnes image_id et, facultatif, note) : relecture de ces images, "
                                        "dans l'ordre du fichier ; la note s'affiche avec l'image")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    subset = load_json(os.path.join(DATA, "coco_subset.json"), None)
    if subset is None:
        sys.exit("data/coco_subset.json introuvable : lancer d'abord dataset_generation/prepare_v2.py")
    v1 = load_json(os.path.join(DATA, "dataset.json"), {})
    main_path = os.path.join(DATA, "annotations_v2.json")
    out_path = os.path.join(DATA, "annotations_v2_controle.json") if args.controle else main_path
    empty = {"version": 2, "guide": "docs/guide_annotation.md", "images": {}}
    store = load_json(out_path, empty)
    queue = build_queue(args, subset, load_json(main_path, empty)["images"])
    if not queue:
        sys.exit("aucune image à annoter")
    notes = {}
    if args.liste:
        df = pd.read_csv(args.liste, dtype={"image_id": str})
        if "note" in df:
            for k, n in zip(df["image_id"], df["note"]):
                notes.setdefault(k, []).append(str(n))
    # reprendre à la première image pas encore traitée (en relecture : pas encore relue)
    done = (lambda k: "relecture" in store["images"].get(k, {})) if args.liste else (lambda k: k in store["images"])
    start = next((i for i, k in enumerate(queue) if not done(k)), len(queue) - 1)

    def view(idx):
        """Tout ce qu'il faut afficher pour l'image idx de la file."""
        image_id = queue[idx]
        entry = subset[image_id]
        insts = instances_of(entry)
        by_id = {i["id"]: i for i in insts}
        saved = store["images"].get(image_id, {})
        hint = None if (args.controle or args.liste) else v1_pair(image_id, entry, v1)
        pairs = [pq for pq in candidate_pairs(insts, saved.get("paires", []), hint)
                 if pq[0] in by_id and pq[1] in by_id]
        labels = {(s["personne"], s["objet"]): s["label"] for s in saved.get("paires", [])}
        img = Image.open(os.path.join(DATA, "raw_images", f"{image_id}.jpg"))

        n_done = sum(done(k) for k in queue)
        info = [f"**Image {idx + 1} / {len(queue)}** — `{image_id}` ({entry['source']}) — {n_done} déjà traitées"]
        if hint:
            names = f"{by_id[hint[0]]['nom']}–{by_id[hint[1]]['nom']}" if hint[0] in by_id and hint[1] in by_id else "?"
            info.append(f"Label v1 : *{hint[2]}* sur la paire {names} (ancienne définition, pour info)")
        if saved:
            info.append(f"Déjà enregistrée : **{saved['statut']}**")
        for n in notes.get(image_id, []):
            info.append(f"À revoir : {n}")
        if len(pairs) > N_SLOTS:
            info.append(f"{len(pairs)} paires plausibles, seules les {N_SLOTS} plus proches sont affichées")
        pairs = pairs[:N_SLOTS]

        slot_updates = []
        for k in range(N_SLOTS):
            if k < len(pairs):
                p, o = by_id[pairs[k][0]], by_id[pairs[k][1]]
                slot_updates += [gr.Image(value=draw_pair(img, p, o), visible=True),
                                 gr.Radio(value=labels.get(pairs[k], "aucune"), label=f"{p['nom']} – {o['nom']}",
                                          visible=True)]
            else:
                slot_updates += [gr.Image(value=None, visible=False), gr.Radio(value="aucune", visible=False)]
        persons = [i["nom"] for i in insts if i["categorie"] == "person"]
        objects = [i["nom"] for i in insts if i["categorie"] != "person"]
        return [idx, pairs, time.time(), "\n\n".join(info), draw_all(img, insts),
                gr.Dropdown(choices=persons, value=None), gr.Dropdown(choices=objects, value=None),
                saved.get("commentaire", "")] + slot_updates

    def record(idx, pairs, t0, comment, statut, *labels):
        image_id = queue[idx]
        previous = store["images"].get(image_id)
        store["images"][image_id] = {
            "statut": statut,
            "paires": [] if statut == "inutilisable" else
            [{"personne": p, "objet": o, "label": lab} for (p, o), lab in zip(pairs, labels) if lab != "aucune"],
            "commentaire": comment,
            "duree_s": round(time.time() - t0, 1),
            "date": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        if args.liste and previous:
            # relecture : on garde la première annotation (durée, date, paires) pour mesurer les changements
            entry = store["images"][image_id]
            entry["relecture"], entry["duree_relecture_s"] = entry["date"], entry["duree_s"]
            entry["duree_s"], entry["date"] = previous["duree_s"], previous["date"]
            entry["paires_avant_relecture"] = previous.get("paires_avant_relecture", previous["paires"])
            entry["statut_avant_relecture"] = previous.get("statut_avant_relecture", previous["statut"])
        save_json(out_path, store)

    def add_pair(idx, pairs, pname, oname, *labels):
        """Ajoute une paire choisie à la main en tête de liste, en gardant les labels déjà cochés."""
        insts = {i["nom"]: i["id"] for i in instances_of(subset[queue[idx]])}
        if pname not in insts or oname not in insts:
            return [pairs] + [gr.skip()] * (2 * N_SLOTS)
        new = (insts[pname], insts[oname])
        current = dict(zip(pairs, labels))
        pairs = list(dict.fromkeys([new] + list(pairs)))[:N_SLOTS]
        img = Image.open(os.path.join(DATA, "raw_images", f"{queue[idx]}.jpg"))
        by_id = {i["id"]: i for i in instances_of(subset[queue[idx]])}
        out = [pairs]
        for k in range(N_SLOTS):
            if k < len(pairs):
                p, o = by_id[pairs[k][0]], by_id[pairs[k][1]]
                out += [gr.Image(value=draw_pair(img, p, o), visible=True),
                        gr.Radio(value=current.get(pairs[k], "aucune"), label=f"{p['nom']} – {o['nom']}", visible=True)]
            else:
                out += [gr.Image(visible=False), gr.Radio(visible=False)]
        return out

    with gr.Blocks(title="Annotation HOI v2") as app:
        gr.Markdown("### Annotation HOI v2 — règles : `docs/guide_annotation.md`"
                    + (" — **mode contrôle (à l'aveugle)**" if args.controle else ""))
        s_idx, s_pairs, s_t0 = gr.State(), gr.State(), gr.State()
        with gr.Row():
            with gr.Column(scale=3):
                info = gr.Markdown()
                image = gr.Image(type="pil", interactive=False, show_label=False, height=620)
                with gr.Row():
                    prev_btn = gr.Button("← Précédente")
                    bad_btn = gr.Button("Image inutilisable")
                    next_btn = gr.Button("Enregistrer et suivante →", variant="primary")
                comment = gr.Textbox(label="Commentaire (facultatif)", lines=1)
                with gr.Row():
                    dd_p = gr.Dropdown(label="Personne", choices=[])
                    dd_o = gr.Dropdown(label="Objet", choices=[])
                    add_btn = gr.Button("Ajouter la paire")
            with gr.Column(scale=4):
                slots = []
                for _ in range(N_SLOTS // 2):
                    with gr.Row():
                        for _ in range(2):
                            with gr.Column(min_width=260):
                                slots.append(gr.Image(type="pil", interactive=False, show_label=False,
                                                      height=200, visible=False))
                                slots.append(gr.Radio(choices=LABELS, value="aucune", visible=False))
        radios = slots[1::2]
        outputs = [s_idx, s_pairs, s_t0, info, image, dd_p, dd_o, comment] + slots

        def go(delta, statut=None):
            def fn(idx, pairs, t0, comment_text, *labels):
                if statut:
                    record(idx, pairs, t0, comment_text, statut, *labels)
                return view(min(max(idx + delta, 0), len(queue) - 1))
            return fn

        inputs = [s_idx, s_pairs, s_t0, comment] + radios
        next_btn.click(go(1, "annotee"), inputs, outputs)
        bad_btn.click(go(1, "inutilisable"), inputs, outputs)
        prev_btn.click(go(-1), inputs, outputs)
        add_btn.click(add_pair, [s_idx, s_pairs, dd_p, dd_o] + radios, [s_pairs] + slots)
        app.load(lambda: view(start), None, outputs)

    print(f"{len(queue)} images dans la file, reprise à l'image {start + 1} ; sortie : {os.path.relpath(out_path, REPO_ROOT)}")
    app.launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"), server_port=args.port)


if __name__ == "__main__":
    main()
