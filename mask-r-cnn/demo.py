"""
Démo en ligne de commande : prédit les interactions personne / objet (vélo, skateboard) sur une ou plusieurs
images et enregistre les images annotées.

Usage (depuis la racine du repo) :
    python mask-r-cnn/demo.py examples/*.jpg --out outputs/
"""
import argparse
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inference import DEFAULT_WEIGHTS, describe, draw, load_model, predict  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", help="chemins des images")
    parser.add_argument("--out", default="outputs", help="dossier de sortie des images annotées")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS, help="poids de la tête HOI (la configuration est lue dans le .json à côté)")
    parser.add_argument("--device", default=None, help="cpu ou cuda (auto par défaut)")
    args = parser.parse_args()

    model = load_model(args.weights, args.device)
    os.makedirs(args.out, exist_ok=True)
    for path in args.images:
        image = Image.open(path)
        result = predict(model, image)
        out_path = os.path.join(args.out, os.path.splitext(os.path.basename(path))[0] + "_hoi.jpg")
        draw(image, result).save(out_path, quality=90)
        print(f"{os.path.basename(path)} : {describe(result)}  ->  {out_path}")
        for p in result['relations'][:5]:
            probs = ", ".join(f"{c} {v:.2f}" for c, v in zip(("not concerned", "using", "passif"), p['probs']))
            print(f"    personne {p['person_idx'] + 1} / {p['object']} {p['object_idx'] + 1} : {p['label']} ({probs})")
        if len(result['relations']) > 5:
            print(f"    ... et {len(result['relations']) - 5} autres")

if __name__ == "__main__":
    main()
