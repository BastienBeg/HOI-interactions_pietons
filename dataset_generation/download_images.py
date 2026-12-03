"""
Télécharge les images COCO référencées dans data/dataset.json vers data/raw_images/.

Usage (depuis la racine du repo) :
    python dataset_generation/download_images.py
"""
import argparse
import os

import utils

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", default=os.path.join(REPO_ROOT, "data", "dataset.json"))
    parser.add_argument("--root-dir", default=os.path.join(REPO_ROOT, "data"))
    args = parser.parse_args()

    data = utils.load_dataset(args.json)
    utils.download_raw_images(data, root_dir=args.root_dir)
