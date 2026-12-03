# Détection d'interactions humain-objet (HOI) avec Mask R-CNN

Extension de Mask R-CNN avec une tête de classification d'interactions : pour chaque paire
(personne, vélo ou skateboard) détectée dans une image, le modèle prédit si la personne
**utilise** l'objet (*using* : roule dessus), l'a **avec elle sans l'utiliser** (*passif* : le pousse,
le porte, est à côté) ou **n'est pas concernée** par cet objet.
Le modèle est entraîné sur un dataset de **1033 images annotées par nos soins** à partir de MS-COCO.

Projet de recherche d'un semestre (TX) à l'UTC (Université de Technologie de Compiègne),
réalisé en binôme et encadré par Julien Moreau, enseignant-chercheur au laboratoire Heudiasyc.

<p align="center">
  <img src="docs/images/demo.gif" alt="Démo : image, détections Mask R-CNN, puis paire principale et interaction prédite" width="560">
</p>

| Vélo — using | Vélo — passif | Skateboard — using | Skateboard — passif |
|---|---|---|---|
| ![](docs/images/velo_using.jpg) | ![](docs/images/velo_passif.jpg) | ![](docs/images/skate_using.jpg) | ![](docs/images/skate_passif.jpg) |

*Images du jeu de test (jamais vues pendant l'entraînement). En bleu la personne, en orange l'objet de la
paire principale ; en gris les autres détections. Sources et licences : [examples/ATTRIBUTIONS.md](examples/ATTRIBUTIONS.md).*

## Points clés

- **Dataset construit de zéro** : outil d'annotation interactif (sélection des masques COCO + label d'interaction),
  1033 images annotées, format JSON léger (masques compressés, images retéléchargées depuis COCO).
- **Architecture** : Mask R-CNN R50-FPN pré-entraîné et gelé ; tête HOI (≈ 771 k paramètres) qui fusionne
  les features visuelles RoIAlign de la personne et de l'objet avec 14 features géométriques de la paire.
- **Entraînement sur CPU** : Mask R-CNN étant gelé, ses sorties sont calculées une seule fois et mises en cache ;
  l'entraînement de la tête prend ensuite ~4 s par epoch sur CPU (contre ~107 s par epoch sur GPU avec
  l'ancien pipeline de bout en bout).
- **Évaluation rigoureuse** : split stratifié train / val / test, choix de l'epoch sur la validation,
  résultats sur le test, moyenne et écart-type sur 5 graines.
- **Démo** : script en ligne de commande et interface web Gradio, sur CPU, dans un conteneur Docker.

## Résultats

Évaluation sur le jeu de test (156 images, 15 % du dataset). Deux façons de lire la sortie du modèle :

- **TP (toutes paires)** : le modèle choisit lui-même la paire principale de l'image (la paire au plus fort score
  *using* ou *passif*). La prédiction est correcte si c'est la paire annotée **et** que l'interaction est la bonne.
  C'est le cas d'usage réel.
- **BP (bonne paire)** : on regarde directement la prédiction du modèle pour la paire annotée. Mesure la qualité
  de la classification de l'interaction seule.

Dans les deux cas, toutes les images comptent : si Mask R-CNN ne détecte pas la personne ou l'objet annoté,
c'est une erreur.

| Moyenne ± écart-type sur 5 graines | Accuracy | F1 macro (using, passif) |
|---|---|---|
| **TP — global** | **72,9 % ± 2,5** | **0,74 ± 0,03** |
| TP — vélo | 61,9 % ± 1,8 | |
| TP — skateboard | 80,2 % ± 3,7 | |
| **BP — global** | **79,7 % ± 4,2** | **0,78 ± 0,04** |
| BP — vélo | 71,3 % ± 5,4 | |
| BP — skateboard | 85,3 % ± 3,7 | |
| Paire annotée détectée par Mask R-CNN | 95,4 % ± 2,0 | |

Chaque graine change le split train / val / test et l'initialisation de la tête
([mask-r-cnn/results/seeds/summary.json](mask-r-cnn/results/seeds/summary.json)).
Les poids fournis dans `model/hoi_head.pth` correspondent au run de référence (graine 42) :
70,5 % d'accuracy TP et 0,75 de F1 macro TP sur son jeu de test.

<p align="center">
  <img src="mask-r-cnn/results/baseline/confusion_TP_test.png" alt="Matrices de confusion TP sur le jeu de test" width="900">
</p>

La colonne *non trouvée / not concerned* regroupe les images où le modèle n'a pas retenu la paire annotée
(paire non détectée par Mask R-CNN, ou autre paire jugée principale). C'est la première source d'erreur,
devant la confusion *using* / *passif*.

<details>
<summary>Courbes d'entraînement et matrices BP</summary>

![Courbes d'entraînement](mask-r-cnn/results/baseline/training_curves.png)

La loss de validation remonte dès les premières epochs : la tête sur-apprend vite sur 722 images d'entraînement.
L'epoch retenue est celle qui maximise le F1 macro TP en validation (epoch 13 pour le run de référence).

![Matrices de confusion BP](mask-r-cnn/results/baseline/confusion_BP_test.png)

</details>

<details>
<summary>Comparaison avec les résultats du rapport de 2025</summary>

Le rapport de fin de TX ([archive/rapport_TX_HOI_2025.pdf](archive/rapport_TX_HOI_2025.pdf)) annonçait 60,1 % en TP
(vélo 35 %, skateboard 74,6 %) et 75,2 % en BP. Ces chiffres ne sont pas directement comparables :

- ils étaient mesurés sur la validation, qui servait aussi à choisir l'epoch, et sans compter les images sans détection ;
- le code de l'époque contenait un bug : avec un batch de 4 images, les features RoI des images 2 à 4 étaient
  extraites sur la carte de features de la première image. Le modèle s'entraînait donc en grande partie sur
  des features incohérentes.

Après correction du bug et avec un protocole plus strict, l'accuracy TP sur vélo passe de 35 % à ~62 %.
Le code et les figures de 2025 sont conservés dans [archive/](archive/).

</details>

## Architecture

```mermaid
flowchart LR
    I[Image] --> M["Mask R-CNN R50-FPN<br/>pré-entraîné COCO, gelé"]
    M -- "boîtes personnes<br/>(score > 0,5)" --> R["RoIAlign 7×7<br/>sur la FPN"]
    M -- "boîtes vélos / skateboards" --> R
    R -- "[N_h, 256, 7, 7]" --> H["CNN personne<br/>256 → 128 → 32 → 8"]
    R -- "[N_o, 256, 7, 7]" --> O["CNN objet<br/>256 → 128 → 32 → 8"]
    H --> P["toutes les paires N_h × N_o<br/>392 + 392 + 14 = 798"]
    O --> P
    G["14 features géométriques<br/>tailles, centres, distance, IoU"] --> P
    P --> C["MLP 798 → 128 → 3"]
    C --> S["not concerned / using / passif"]
```

- **Détection** : Mask R-CNN de torchvision (poids COCO), entièrement gelé. On garde les personnes, vélos et
  skateboards détectés avec un score > 0,5.
- **Features visuelles** : RoIAlign multi-échelle sur la FPN pour chaque boîte, puis un petit CNN séparé pour
  les personnes et pour les objets (l'interaction est asymétrique), aplati en 392 valeurs.
- **Features géométriques** (14 par paire, boîtes normalisées) : largeur et hauteur de chaque boîte, centres,
  vecteur et distance entre les centres, rapport des tailles, IoU.
- **Classification** : un MLP classe chaque paire en 3 classes. La classe *not concerned* permet au modèle
  de désigner lui-même la paire principale parmi toutes les combinaisons.
- **Entraînement** : seule la paire correspondant à l'annotation (appariement par IoU > 0,5 sur les deux boîtes)
  reçoit le label *using* ou *passif*, les autres paires sont *not concerned*. Entropie croisée pondérée
  `[0,1 ; 0,5 ; 2,0]` contre le déséquilibre des classes, Adam (lr 5e-4), batch de 4 images.

Code : [mask_rcnn.py](mask-r-cnn/mask_rcnn.py) (modèle), [hoi_head.py](mask-r-cnn/hoi_head.py) (tête HOI),
[train_head.py](mask-r-cnn/train_head.py) (entraînement et évaluation).
Détail du fonctionnement de Mask R-CNN et du branchement de la tête : [docs/fonctionnement_mask_rcnn.md](docs/fonctionnement_mask_rcnn.md).

## Dataset

Construit à partir de MS-COCO 2017 (images contenant au moins une personne et un vélo ou un skateboard),
avec un outil d'annotation développé pour le projet ([dataset_generation/](dataset_generation/)) :
affichage des masques COCO, clic sur la personne et l'objet de la paire principale, choix de l'interaction,
bouton pour passer les images ambiguës.

| | using | passif | total |
|---|---|---|---|
| Vélo | 250 | 162 | 412 |
| Skateboard | 549 | 72 | 621 |
| **Total** | 799 | 234 | **1033** |

Une seule paire annotée par image. Le fichier [data/dataset.json](data/dataset.json) (2,7 Mo) contient pour chaque
image l'URL COCO, les masques compressés et les boîtes de la personne et de l'objet, et le label ; les images
(163 Mo) se retéléchargent en une minute.

<details>
<summary>Format d'une entrée</summary>

```json
"000000162858": {
  "id_image": "000000162858",
  "nom_image": "000000162858.jpg",
  "chemin_image": "raw_images/000000162858.jpg",
  "url_coco": "http://images.cocodataset.org/val2017/000000162858.jpg",
  "type_image": "bicycle",
  "masques": {
    "person":  [{"mask": {"compressed_data": "...", "shape": [...]}, "_mask_encoding": "compressed", "bbox": [x, y, w, h]}],
    "bicycle": [{"mask": {"compressed_data": "...", "shape": [...]}, "_mask_encoding": "compressed", "bbox": [x, y, w, h]}]
  },
  "label": "using"
}
```

Boîtes au format COCO `[x, y, largeur, hauteur]`, normalisées entre 0 et 1.

</details>

## Démarrage rapide

Tout tourne sur CPU. Les commandes sont à lancer depuis la racine du repo.

### Avec Docker (recommandé)

```bash
git clone https://github.com/BastienBeg/HOI-interactions_pietons.git
cd HOI-interactions_pietons
docker build -t hoi-pietons .

# Démo en ligne de commande sur les images d'exemple -> images annotées dans outputs/
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD":/workspace hoi-pietons \
    python mask-r-cnn/demo.py examples/*.jpg --out outputs

# Interface web, puis ouvrir http://localhost:7860
docker run --rm --user "$(id -u):$(id -g)" -p 7860:7860 -v "$PWD":/workspace hoi-pietons \
    python mask-r-cnn/app.py
```

Au premier lancement, torchvision télécharge les poids COCO de Mask R-CNN (170 Mo, mis en cache dans `.cache/`).
Le repo contient aussi une configuration [devcontainer](.devcontainer/devcontainer.json) pour VS Code.

### Sans Docker

Python 3.12 :

```bash
python -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2  # version CPU
pip install -r requirements.txt
python mask-r-cnn/demo.py examples/*.jpg --out outputs
```

### Réentraîner et évaluer

```bash
python dataset_generation/download_images.py      # 1033 images COCO -> data/raw_images/ (~1 min)
python mask-r-cnn/cache_features.py               # passe Mask R-CNN une fois (~26 min sur CPU 16 cœurs)
python mask-r-cnn/train_head.py --config mask-r-cnn/configs/baseline.json   # ~6 min pour 100 epochs
python mask-r-cnn/run_seeds.py                    # 5 graines, moyenne et écart-type
```

`train_head.py` écrit les poids dans `model/hoi_head.pth` et les métriques, courbes et matrices de confusion dans
`mask-r-cnn/results/baseline/`. Les hyperparamètres se règlent dans le fichier de config JSON.

## Limites et pistes

- **Choix de la paire principale** : c'est la première source d'erreur. Quand plusieurs personnes et plusieurs objets
  sont proches, le modèle peut associer la mauvaise personne à l'objet (ci-dessous à gauche : trois paires à ~100 %
  *passif*, la mauvaise est retenue).
- **Détection** : environ 5 % des paires annotées ne sont pas détectées par Mask R-CNN (skateboard vu du dessus ou
  de profil, objet très petit) ; la tête HOI ne peut alors rien prédire.
- **Données** : peu d'exemples *passif* en skateboard (72), annotations parfois ambiguës (cycliste à l'arrêt les
  pieds au sol), une seule paire annotée par image.
- **Sur-apprentissage** : la meilleure epoch arrive tôt (entre 5 et 13 selon la graine).

| Mauvaise paire retenue | Skateboard vu du dessus |
|---|---|
| ![](docs/images/limite_choix_paire.jpg) | ![](docs/images/limite_vue_dessus.jpg) |

Pistes : régularisation de la tête (dropout, weight decay, tête plus légère), augmentation des données (flip
horizontal mis en cache), réannotation des cas ambigus côté vélo, annotation de toutes les paires d'une image,
fine-tuning partiel de Mask R-CNN.

## Structure du repo

```
├── mask-r-cnn/
│   ├── mask_rcnn.py          # Mask R-CNN + extraction des features RoI + tête HOI
│   ├── hoi_head.py           # tête HOI (CNN personne / objet, features géométriques, MLP)
│   ├── custom_dl.py          # dataset PyTorch et appariement prédictions / annotations
│   ├── cache_features.py     # pré-calcul des sorties de Mask R-CNN
│   ├── train_head.py         # entraînement et évaluation de la tête HOI
│   ├── run_seeds.py          # évaluation sur plusieurs graines
│   ├── inference.py          # prédiction et affichage
│   ├── demo.py, app.py       # démo en ligne de commande et interface Gradio
│   ├── configs/, results/    # configuration et résultats de référence
│   └── fonctionnement_mask_rcnn/   # exploration de l'architecture Mask R-CNN
├── dataset_generation/       # outil d'annotation et téléchargement des images
├── data/dataset.json         # annotations (1033 images)
├── model/hoi_head.pth        # poids de la tête HOI (3 Mo)
├── examples/                 # images d'exemple (COCO, licences CC)
├── docs/                     # notes d'architecture, images du README, script du GIF
└── archive/                  # rapport de 2025, ancien pipeline, phase de perception Detectron2
```

## Contexte et crédits

Projet réalisé en 2025 dans le cadre d'une TX (projet de recherche d'un semestre) à l'UTC, par
**Bastien Béghin** et **Oscar Letulier**, encadré par **Julien Moreau** (enseignant-chercheur, laboratoire Heudiasyc).
Le projet est parti d'un besoin de perception pour un véhicule autonome (association Utonome) avant de se
recentrer sur la détection d'interactions ; cette première phase (segmentation panoptique avec Detectron2,
nœud ROS 2) est archivée dans [archive/perception_detectron2/](archive/perception_detectron2/).
Le code a été repris en 2026 : correction du bug de batch, entraînement sur cache, nouveau protocole
d'évaluation, démo.

Images : [MS-COCO](https://cocodataset.org) (annotations sous licence CC BY 4.0, images sous la licence Flickr
de chaque photo). Code sous licence MIT (voir [LICENSE](LICENSE)).

---

## English summary

Human-object interaction (HOI) detection built on top of Mask R-CNN. A frozen COCO-pretrained Mask R-CNN
(torchvision, R50-FPN) detects people, bicycles and skateboards; a lightweight HOI head (~771k parameters)
combines RoIAlign features of each person / object pair with 14 geometric features and classifies every pair as
*using*, *passive* or *not concerned*. The model is trained on a custom dataset of 1,033 COCO images annotated
with a purpose-built annotation tool.

Because the detector is frozen, its outputs are cached once, which makes training the head fast on CPU
(~4 s per epoch). On a held-out test set (5 seeds), the model picks the right pair and the right interaction in
72.9 % ± 2.5 of images (macro F1 0.74), and classifies the annotated pair correctly in 79.7 % ± 4.2 of images.
A command-line demo and a Gradio web app run on CPU in Docker (see *Démarrage rapide*).

Semester research project at UTC, by Bastien Béghin and Oscar Letulier, supervised by Julien Moreau (Heudiasyc lab).
