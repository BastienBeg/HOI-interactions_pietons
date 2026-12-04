"""
Interface web de démo (Gradio) : déposer une image, le modèle affiche toutes les relations
personne / objet prédites (using / passif) et le score des paires détectées.

Usage (depuis la racine du repo) :
    python mask-r-cnn/app.py            # puis ouvrir http://localhost:7860
"""
import glob
import os
import sys

import gradio as gr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inference import REPO_ROOT, describe, draw, load_model, predict  # noqa: E402

model = load_model()


def run(image, show_masks):
    if image is None:
        return None, "", []
    result = predict(model, image)
    rows = [[p['person_idx'] + 1, f"{p['object']} {p['object_idx'] + 1}", p['label'],
             *[round(v, 3) for v in p['probs']], p['status']] for p in result['pairs'][:30]]
    return draw(image, result, show_masks), f"### {describe(result)}", rows


with gr.Blocks(title="Détection d'interactions humain-objet") as demo:
    gr.Markdown(
        "## Détection d'interactions humain-objet (vélo, skateboard)\n"
        "Mask R-CNN (pré-entraîné COCO, gelé) détecte les personnes et les objets ; une tête HOI entraînée "
        "sur notre dataset classe chaque paire en *using* (la personne est sur l'objet), *passif* (elle le "
        "tient ou est à côté) ou *not concerned*. Chaque relation prédite a sa couleur ; les autres détections "
        "sont en gris. Les paires dont la personne fait moins de 50 px de haut ou l'objet moins de 20 px sont "
        "ignorées (trop petites pour juger).")
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Image")
            masks = gr.Checkbox(value=True, label="Afficher les masques des relations")
            btn = gr.Button("Analyser", variant="primary")
        with gr.Column():
            out_img = gr.Image(type="pil", label="Résultat")
            out_txt = gr.Markdown()
    table = gr.Dataframe(headers=["personne", "objet", "prédiction", "not concerned", "using", "passif", "remarque"],
                         label="Paires détectées (triées par score d'interaction, 30 premières)")
    examples = sorted(glob.glob(os.path.join(REPO_ROOT, "examples", "*.jpg")))
    if examples:
        gr.Examples(examples=[[e, True] for e in examples], inputs=[inp, masks])
    btn.click(run, inputs=[inp, masks], outputs=[out_img, out_txt, table])

if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"))
