"""
Bannière du README (docs/images/banner.png) : titre et trois images d'exemple déjà dans docs/images/.

Usage (depuis la racine du repo) : python docs/make_banner.py
"""
import os

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGES = os.path.join(ROOT, "docs", "images")
TILES = ["velo_using.jpg", "skate_using.jpg", "multi_351439.jpg"]
W, H = 1280, 340
BG, FG, MUTED = (24, 32, 44), (245, 247, 250), (160, 172, 188)


def font(size, bold=False):
    return ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold" if bold else "DejaVu Sans"), size)


def main():
    banner = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(banner)
    draw.text((56, 70), "Détection d'interactions", fill=FG, font=font(44, bold=True))
    draw.text((56, 126), "humain-objet", fill=FG, font=font(44, bold=True))
    draw.text((56, 200), "Mask R-CNN + tête HOI, sur CPU", fill=MUTED, font=font(24))
    draw.text((56, 238), "Personne et vélo ou skateboard : using / passif", fill=MUTED, font=font(20))
    draw.text((56, 270), "Projet de recherche UTC, laboratoire Heudiasyc", fill=MUTED, font=font(20))

    # trois images complètes (sans recadrage : les boîtes et étiquettes restent visibles)
    x0, tile_w, tile_h, gap = 700, 168, 276, 14
    for k, name in enumerate(TILES):
        img = Image.open(os.path.join(IMAGES, name)).convert("RGB")
        img.thumbnail((tile_w, tile_h))
        x = x0 + k * (tile_w + gap) + (tile_w - img.width) // 2
        banner.paste(img, (x, (H - img.height) // 2))
    banner.save(os.path.join(IMAGES, "banner.png"), optimize=True)
    print(os.path.getsize(os.path.join(IMAGES, "banner.png")) // 1024, "Ko")


if __name__ == "__main__":
    main()
