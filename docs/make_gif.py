"""
Génère l'animation du README (docs/images/demo.gif) à partir des images de examples/ :
pour chaque image, image brute -> détections Mask R-CNN -> relations prédites (interaction de chaque paire).

Usage (depuis la racine du repo) :
    python docs/make_gif.py
"""
import os
import sys

from PIL import Image, ImageDraw

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "mask-r-cnn"))
from inference import _font, draw, load_model, predict  # noqa: E402

EXAMPLES = ["velo_using", "skate_using", "limite_choix_paire", "multi_216930"]
SIZE = (560, 420)
STEPS = [("1. image", 900), ("2. détections Mask R-CNN", 900), ("3. relations prédites", 2400)]


def fit(img):
    """Redimensionne l'image dans le cadre SIZE (fond sombre) et ajoute la légende de l'étape."""
    canvas = Image.new("RGB", SIZE, (20, 20, 20))
    img = img.copy()
    img.thumbnail((SIZE[0], SIZE[1] - 28))
    canvas.paste(img, ((SIZE[0] - img.width) // 2, 0))
    return canvas


def caption(canvas, text):
    d = ImageDraw.Draw(canvas)
    d.text((10, SIZE[1] - 24), text, fill=(235, 235, 235), font=_font(16))
    return canvas


def main():
    model = load_model()
    frames, durations = [], []
    for name in EXAMPLES:
        image = Image.open(os.path.join(REPO_ROOT, "examples", f"{name}.jpg")).convert("RGB")
        result = predict(model, image)
        detections_only = dict(result, relations=[])  # boîtes des personnes / objets, sans la tête HOI
        for (label, duration), img in zip(STEPS, (image, draw(image, detections_only, banner=False), draw(image, result))):
            frames.append(caption(fit(img), label))
            durations.append(duration)

    out = os.path.join(REPO_ROOT, "docs", "images", "demo.gif")
    frames = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print(f"{out} ({os.path.getsize(out) / 1e6:.1f} Mo, {len(frames)} images)")


if __name__ == "__main__":
    main()
