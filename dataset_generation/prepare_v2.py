"""
Prépare l'annotation v2 (toutes les paires de chaque image, voir docs/guide_annotation.md).

1. Télécharge les annotations d'instances COCO 2017 (annotations_trainval2017.zip, ~240 Mo, une seule fois).
2. Garde, pour les images du dataset v1 et celles du skipfile, toutes les instances personne / vélo / skateboard
   (boîte, polygones du masque, identifiant d'annotation COCO) -> data/coco_subset.json.
3. Télécharge les images qui manquent dans data/raw_images/.

Usage (depuis la racine du repo) :
    python dataset_generation/prepare_v2.py
"""
import json
import os
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import utils

DATA = os.path.join(utils.REPO_ROOT, "data")
COCO_DIR = os.path.join(DATA, "coco")
ZIP_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
CATEGORIES = {1: "person", 2: "bicycle", 41: "skateboard"}
OUT = os.path.join(DATA, "coco_subset.json")


def download(url, path):
    if not os.path.exists(path):
        print(f"téléchargement de {url}")
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)


def main():
    os.makedirs(COCO_DIR, exist_ok=True)
    zip_path = os.path.join(COCO_DIR, "annotations_trainval2017.zip")
    download(ZIP_URL, zip_path)

    with open(os.path.join(DATA, "dataset.json")) as f:
        v1 = json.load(f)
    wanted = {int(k): "v1" for k in v1}
    for k in filter(None, utils.get_skip_list()):
        wanted.setdefault(int(k), "skipfile")

    subset = {}
    with zipfile.ZipFile(zip_path) as z:
        for split in ("train2017", "val2017"):
            print(f"lecture de instances_{split}.json")
            with z.open(f"annotations/instances_{split}.json") as f:
                coco = json.load(f)
            for img in coco["images"]:
                if img["id"] in wanted:
                    subset[f"{img['id']:012d}"] = {
                        "source": wanted[img["id"]], "split": split, "url": img["coco_url"],
                        "largeur": img["width"], "hauteur": img["height"], "licence": img["license"],
                        "instances": []}
            for ann in coco["annotations"]:
                key = f"{ann['image_id']:012d}"
                if key in subset and ann["category_id"] in CATEGORIES:
                    subset[key]["instances"].append({
                        "id": ann["id"], "categorie": CATEGORIES[ann["category_id"]],
                        "bbox": ann["bbox"],  # [x, y, largeur, hauteur] en pixels
                        "iscrowd": ann["iscrowd"],
                        "polygones": ann["segmentation"] if not ann["iscrowd"] else []})
            del coco

    missing = set(f"{k:012d}" for k in wanted) - set(subset)
    print(f"{len(subset)} images retrouvées dans COCO ({len(missing)} introuvables)")
    with open(OUT, "w") as f:
        json.dump(subset, f)
    print(f"-> {os.path.relpath(OUT, utils.REPO_ROOT)}")

    todo = [(k, v["url"]) for k, v in subset.items()
            if not os.path.exists(os.path.join(DATA, "raw_images", f"{k}.jpg"))]
    print(f"{len(todo)} images à télécharger")

    def fetch(item):
        k, url = item
        try:
            download(url, os.path.join(DATA, "raw_images", f"{k}.jpg"))
            return True
        except Exception as e:  # noqa: BLE001
            print(f"échec {k} : {e}")
            return False

    os.makedirs(os.path.join(DATA, "raw_images"), exist_ok=True)
    with ThreadPoolExecutor(10) as ex:
        ok = sum(ex.map(fetch, todo))
    print(f"{ok}/{len(todo)} images téléchargées")


if __name__ == "__main__":
    main()
