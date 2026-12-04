<p align="center">
  <img src="docs/images/banner.png" alt="Détection d'interactions humain-objet (HOI) avec Mask R-CNN" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.15%20(CPU)-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.15, CPU">
  <img src="https://img.shields.io/badge/Docker-Dockerfile%20fourni-2496ED?logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/licence-MIT-green" alt="Licence MIT">
</p>

<h1 align="center">Détection d'interactions humain-objet (HOI) avec Mask R-CNN</h1>

Extension de Mask R-CNN avec une tête de classification d'interactions : pour chaque paire
(personne, vélo ou skateboard) détectée dans une image, le modèle prédit si la personne est **sur** l'objet
(*using* : elle roule, ou elle est assise ou à califourchon dessus), **à pied avec lui ou à côté**
(*passif* : elle le tient, le pousse, le porte) ou **sans relation** avec lui. Le modèle donne **toutes les
relations** d'une image, pas seulement une paire principale.
Il est entraîné sur un dataset de **988 images et 1236 relations annotées par nos soins** à partir de MS-COCO.

Projet de recherche d'un semestre (TX) à l'UTC (Université de Technologie de Compiègne),
réalisé en binôme et encadré par Julien Moreau, enseignant-chercheur au laboratoire Heudiasyc.

<p align="center">
  <img src="docs/images/demo.gif" alt="Démo : image, détections Mask R-CNN, puis relations prédites" width="560">
</p>

| Vélo - using | Vélo - passif | Skateboard - using | Skateboard - passif |
|---|---|---|---|
| ![](docs/images/velo_using.jpg) | ![](docs/images/velo_passif.jpg) | ![](docs/images/skate_using.jpg) | ![](docs/images/multi_351439.jpg) |

| Plusieurs personnes, deux vélos | Deux relations de nature différente | 
|---|---|
| ![](docs/images/limite_choix_paire.jpg) | ![](docs/images/multi_216930.jpg) |

*Images exclues de l'entraînement du modèle final. Chaque relation prédite a sa couleur (personne et objet
encadrés de la même couleur, étiquette « interaction - objet confiance ») ; les autres détections sont en gris.
Ces images illustrent le fonctionnement, elles ne mesurent pas la performance (voir
[Résultats](#résultats) et [Limites](#limites-et-pistes)). Sources et licences :
[examples/ATTRIBUTIONS.md](examples/ATTRIBUTIONS.md).*

## Points clés

- **Dataset construit de zéro** : outil d'annotation interactif ([dataset_generation/](dataset_generation/)),
  guide d'annotation écrit ([docs/guide_annotation.md](docs/guide_annotation.md)), **toutes les relations de chaque
  image** avec des labels fins (sur l'objet en mouvement ou à l'arrêt, tient, proche), puis une relecture ciblée
  des cas où un modèle entraîné en validation croisée contredit l'annotation.
- **Architecture** : Mask R-CNN R50-FPN pré-entraîné et gelé ; tête HOI (≈ 866 k paramètres) qui fusionne les
  features RoIAlign de la personne et de l'objet, 14 features géométriques, les **masques de la paire** et la
  **pose de la personne** (Keypoint R-CNN, gelé lui aussi).
- **Entraînement sur CPU** : les réseaux gelés sont exécutés une seule fois et leurs sorties mises en cache ;
  entraîner la tête prend ensuite quelques secondes par epoch.
- **Évaluation par relation** en validation croisée (5 blocs, 3 répétitions), avec une comparaison appariée à la
  tête de base : masques et pose apportent **+6,6 points de F1** sur les relations.
- **Échelle de comparaison** : règles sans apprentissage, tête sur la géométrie seule, tête de base, puis une
  référence externe (UPT, modèle publié évalué sans adaptation) : notre tête atteint un niveau proche de cette
  référence, sans la dépasser (voir [la comparaison](#baselines-et-référence-externe-upt)).
- **Démo** : script en ligne de commande et interface web Gradio, sur CPU, dans un conteneur Docker.

## Résultats

Évaluation **par relation**, en validation croisée stratifiée en 5 blocs sur les 988 images : chaque image est
prédite une seule fois, par un modèle qui ne l'a pas vue (dans les 4 blocs d'entraînement, 15 % des images servent
à choisir l'epoch). On répète 3 fois avec des découpages différents, les mêmes pour toutes les variantes.

- **Rappel** : parmi les relations annotées *using* ou *passif*, part de celles dont la paire est détectée par
  Mask R-CNN **et** classée dans la bonne classe.
- **Précision** : parmi les relations prédites *using* ou *passif*, part de celles qui correspondent à une relation
  annotée avec la bonne classe. Une vraie relation que l'annotateur aurait oubliée compte comme une erreur : la
  précision est donc plutôt sous-estimée.
- **F1 relations** : moyenne des F1 de *using* et de *passif*.
- Les paires correctement prédites « aucune relation » ne sont **pas comptées** : elles sont très majoritaires, et
  les compter ferait monter l'exactitude sans refléter la difficulté. « Aucune relation » intervient quand même :
  prédire *using* ou *passif* à tort sur une paire sans relation baisse la précision, et classer « aucune relation »
  une vraie relation baisse le rappel.
- Les paires dont la personne fait moins de 50 px de haut ou l'objet moins de 20 px (racine de l'aire de la boîte)
  sont ignorées, à l'entraînement comme à l'évaluation : 144 relations sur 1236, trop petites pour juger
  ([détails](#annotation-et-dataset)). Les paires en double, c'est-à-dire la même personne ou le même objet
  détecté deux fois, sont supprimées avant le calcul.

| Moyenne ± écart-type entre répétitions, en % | Tête de base | **+ masques + pose** | Écart |
|---|---|---|---|
| **F1 relations** | 62,2 ± 0,9 | **68,8 ± 1,1** | **+6,6** |
| F1 relations - vélo | 58,8 ± 1,1 | 65,8 ± 1,3 | +7,0 |
| F1 relations - skateboard | 63,2 ± 1,6 | 68,7 ± 1,2 | +5,5 |
| F1 *using* | 79,3 ± 0,7 | 84,0 ± 0,5 | +4,7 |
| F1 *passif* | 45,1 ± 1,3 | 53,5 ± 2,4 | +8,4 |
| Précision | 71,9 ± 0,5 | 78,4 ± 1,3 | +6,5 |
| Rappel | 73,5 ± 1,1 | 77,3 ± 0,8 | +3,8 |
| Exactitude sur les relations détectées | 77,7 ± 1,2 | 81,8 ± 0,9 | +4,1 |
| Relations dont la paire est détectée par Mask R-CNN | 94,5 | 94,5 | |

La *tête de base* est celle de la première version (features RoIAlign de la personne et de l'objet, plus la
géométrie). Le gain de F1 est de +5,8, +8,6 et +5,3 points sur les trois répétitions : il est stable, mais
l'écart-type porte sur seulement 3 répétitions, ce qui reste une estimation grossière. Détail et autres variantes :
[mask-r-cnn/results/v2/cv/README.md](mask-r-cnn/results/v2/cv/README.md).

- **Suppression des paires en double** : sans elle, le F1 est de 61,2 (tête de base) et 67,0 (masques + pose). Le
  rappel monte (76,2 et 80,4) mais la précision baisse (66,9 et 72,0), parce que la même relation est comptée deux
  fois quand Mask R-CNN détecte deux fois la même personne.
- **Modèle fourni** : `model/hoi_head_v2.pth` (3,5 Mo, masques + pose), entraîné sur 832 images, avec 147 images pour
  choisir l'epoch (epoch 14) ; 9 images de démonstration sont tenues à l'écart. Sa performance se lit dans le
  tableau ci-dessus (validation croisée) : les métriques de son propre jeu de validation servent à choisir
  l'epoch, elles sont optimistes.

### Baselines et référence externe (UPT)

Pour situer la tête apprise, on la compare à des points de départ simples, puis à une référence externe.
[UPT](https://github.com/fredzzhang/upt) (Zhang et al., CVPR 2022) est un modèle de détection d'interactions publié,
pré-entraîné sur HICO-DET ; nous l'avons évalué **sans aucun entraînement sur nos données**. Il prédit 117 verbes
(*ride*, *hold*, *sit_on*...), qu'une table que nous avons écrite regroupe en *using* et *passif*
([configs/upt_verbes.json](mask-r-cnn/configs/upt_verbes.json)). Mêmes 988 images, même appariement aux relations
annotées, mêmes seuils de taille, mêmes doublons supprimés et même code de métriques pour toutes les lignes.

| En % | F1 relations | vélo | skateboard | F1 *using* | F1 *passif* | précision | rappel |
|---|---|---|---|---|---|---|---|
| Toutes les paires détectées en *using* (sans apprentissage) | 20,0 | 14,3 | 25,7 | 40,1 | 0,0 | 25,5 | 75,0 |
| *Using* si les boîtes se recouvrent (sans apprentissage) | 36,4 | 29,9 | 41,5 | 72,8 | 0,0 | 59,9 | 74,1 |
| Tête sur la géométrie des boîtes seule | 53,4 | 46,5 | 56,9 | 74,7 | 32,0 | 59,9 | 72,0 |
| Tête de base : image + géométrie | 62,2 | 58,8 | 63,2 | 79,3 | 45,1 | 71,9 | 73,5 |
| **Notre tête + masques + pose** | **68,8** | 65,8 | 68,7 | 84,0 | 53,5 | 78,4 | 77,3 |
| Notre tête + masques + pose, seuil réglé (0,4) | 68,9 | 66,0 | 69,0 | 84,0 | 53,9 | 77,8 | 77,9 |
| *Référence externe* : UPT, seuil par défaut (0,2) | 67,4 | 57,7 | 75,7 | 81,8 | 53,0 | 82,2 | 71,2 |
| *Référence externe* : UPT, meilleur seuil (0,05) | 71,2 | 64,2 | 76,3 | 81,9 | 60,5 | 79,7 | 75,6 |

Les modèles entraînés sont en validation croisée (5 blocs, 3 répétitions) ; écarts-types dans
[le détail](mask-r-cnn/results/v2/baseline_upt/README.md) (de 0,5 à 2,8 points selon la colonne). Les règles et UPT
n'ont pas d'entraînement : une seule valeur. Les seuils « réglés » sont choisis sur les prédictions d'évaluation
elles-mêmes, pour notre modèle comme pour UPT.

- **Ce que la tête apprend.** Du recouvrement des boîtes (36,4) à la géométrie seule (53,4), puis à l'image (62,2),
  puis aux masques et à la pose (68,8). Une règle sans apprentissage atteint déjà 72,8 de F1 *using* : la difficulté
  est surtout *passif*, dont le F1 est nul pour les règles, de 32,0 avec la géométrie seule et de 53,5 pour notre
  modèle.
- **Le réglage du seuil ne change rien pour notre modèle** (68,9 contre 68,8) : il est déjà bien calibré.
- **UPT, référence externe.** Notre tête atteint un niveau proche d'UPT utilisé sans adaptation, sans le dépasser :
  67,4 à son seuil par défaut, 71,2 à son meilleur seuil, contre 68,8 à 68,9 pour nous (écart-type de 1,0 à 1,1).
  Les forces sont différentes : UPT est nettement meilleur sur le skateboard (76,3 contre 69,0) et sur *passif*
  (60,5 contre 53,9) ; notre modèle est meilleur sur *using* (84,0 contre 81,9) et sur le vélo (66,0 contre 64,2).
- **Le résultat ne dépend pas de notre table de correspondance** : avec trois variantes (la principale, *using* réduit
  à ride / sit_on / straddle / stand_on, *passif* réduit à carry / hold / push / walk / pick_up), le F1 d'UPT varie de
  71,1 à 71,3 au meilleur seuil et de 66,7 à 67,4 à 0,2.
- **Ce que cette comparaison ne dit pas.** UPT est entraîné sur un jeu de données bien plus grand que le nôtre et sur
  d'autres définitions d'interactions ; il détecte avec DETR et non Mask R-CNN (92,6 % des relations ont une paire
  détectée, contre 94,5 %). HICO-DET et COCO viennent tous deux de Flickr : un recouvrement avec nos images n'a pas
  été vérifié (à confirmer). À l'inverse, la relecture de nos annotations s'est appuyée sur les désaccords de notre
  propre modèle, ce qui l'avantage plutôt. Une comparaison à armes égales demanderait d'adapter UPT à nos données ;
  nous ne l'avons pas fait (entraînement trop lourd sur CPU).

Reproduction : [mask-r-cnn/baselines_simples.py](mask-r-cnn/baselines_simples.py) pour les règles,
[mask-r-cnn/baseline_upt.py](mask-r-cnn/baseline_upt.py) pour UPT (instructions dans son en-tête ; le code et les
poids d'UPT ne sont pas inclus dans le repo), `train_v2.py --config mask-r-cnn/configs/a3/geometrie_seule.json` pour
la géométrie seule et `train_v2.py --sweep` pour le réglage du seuil.

<details>
<summary>Ce qui a été testé d'autre (sur les données de la v1)</summary>

Sur les 1033 images de la première version (une paire par image), en validation croisée, écart de F1 TP à la
tête de base ([mask-r-cnn/results/cv/README.md](mask-r-cnn/results/cv/README.md)) :

| Variante | Écart de F1 TP (points) |
|---|---|
| masques de la paire | +2,6 ± 2,6 |
| pose (Keypoint R-CNN) | +2,4 ± 2,9 |
| dropout 0,3 | +1,4 ± 1,0 |

Dix variantes de régularisation et d'augmentation (dropout, weight decay, label smoothing, bruit sur les boîtes,
flip approché, pondération des classes), mesurées sur 5 graines, n'ont donné aucun gain net : les écarts restent
dans le bruit (≈ 3 points) et plusieurs sont négatifs
([mask-r-cnn/results/experiences/README.md](mask-r-cnn/results/experiences/README.md)). La branche « boîte d'union
de la paire » est implémentée mais n'a pas été évaluée jusqu'au bout.
Constat tiré de ces essais : la tête ne manquait pas de régularisation, elle manquait d'information, d'où les
masques et la pose.

</details>

<details>
<summary>Version 1 : une seule paire annotée par image, définition « pieds sur les pédales »</summary>

La première version du dataset (1033 images, `data/dataset.json`) ne contenait qu'une paire par image, et *using*
y désignait les pieds sur les pédales ou sur la planche, ce qui laissait beaucoup de cas ambigus (cycliste arrêté
les pieds au sol). Les chiffres ci-dessous portent sur cette tâche et **ne sont pas comparables** à ceux de la v2.

Évaluation sur le jeu de test (156 images, 15 % du dataset), moyenne ± écart-type sur 5 graines
([mask-r-cnn/results/seeds/summary.json](mask-r-cnn/results/seeds/summary.json)) :

- **TP (toutes paires)** : le modèle choisit lui-même la paire principale de l'image. La prédiction est correcte
  si c'est la paire annotée **et** que l'interaction est la bonne.
- **BP (bonne paire)** : prédiction du modèle pour la paire annotée, sans tenir compte du choix de la paire.

| | Accuracy | F1 macro (using, passif) |
|---|---|---|
| **TP - global** | **72,9 % ± 2,5** | **0,74 ± 0,03** |
| TP - vélo | 61,9 % ± 1,8 | |
| TP - skateboard | 80,2 % ± 3,7 | |
| **BP - global** | **79,7 % ± 4,2** | **0,78 ± 0,04** |
| BP - vélo | 71,3 % ± 5,4 | |
| BP - skateboard | 85,3 % ± 3,7 | |
| Paire annotée détectée par Mask R-CNN | 95,4 % ± 2,0 | |

Les poids de cette version sont dans `model/hoi_head.pth` (run de référence, graine 42 : 70,5 % d'accuracy TP et
0,75 de F1 macro TP). `inference.load_model("model/hoi_head.pth")` les charge toujours.

![Matrices de confusion TP sur le jeu de test](mask-r-cnn/results/baseline/confusion_TP_test.png)

Le rapport de fin de TX ([archive/rapport_TX_HOI_2025.pdf](archive/rapport_TX_HOI_2025.pdf)) annonçait 60,1 % en TP
(vélo 35 %, skateboard 74,6 %) et 75,2 % en BP. Ces chiffres ne sont pas directement comparables : ils étaient
mesurés sur la validation, qui servait aussi à choisir l'epoch, sans compter les images sans détection ; et le code
de l'époque contenait un bug : avec un batch de 4 images, les features RoI des images 2 à 4 étaient extraites sur
la carte de features de la première image. Le code et les figures de 2025 sont conservés dans [archive/](archive/).

</details>

## Annotation et dataset

Construit à partir de MS-COCO 2017 (images contenant au moins une personne et un vélo ou un skateboard). Les règles
sont dans le [guide d'annotation](docs/guide_annotation.md) ; en résumé, on annote un **label fin**, regroupé en
deux classes à l'entraînement :

| Label fin | Classe | Sens |
|---|---|---|
| `sur_mouvement`, `sur_arret` | *using* | la personne est sur l'objet (roule, ou assise / à califourchon à l'arrêt) |
| `tient`, `proche` | *passif* | à pied avec l'objet (le tient, le pousse, le porte) ou à côté |
| `incertain` | ignoré | relation probable mais impossible à trancher |

Toute paire non annotée est *not concerned*. Cette définition remplace celle de la v1 : être sur le vélo compte,
les pieds sur les pédales n'importent plus. C'est aussi ce qui importe pour un véhicule autonome : une personne
sur son vélo se comporte comme un cycliste, une personne qui le pousse comme un piéton.

| | using | passif | incertain | total |
|---|---|---|---|---|
| Vélo | 349 | 136 | 46 | 531 |
| Skateboard | 585 | 94 | 26 | 705 |
| **Total** | 934 | 230 | 72 | **1236** |

1082 images ont été examinées (les 1033 de la v1 et 49 images écartées à l'époque) : **988 sont utilisables**,
94 ont été marquées inutilisables. 155 images ont au moins deux relations, 829 une seule, 4 aucune. La première
passe a pris 4,4 s par image en médiane.

- **Outil d'annotation** ([dataset_generation/annotation_app.py](dataset_generation/annotation_app.py), Gradio) :
  toutes les instances COCO numérotées, une vignette par paire plausible, un clic par label. Chaque image est
  sauvegardée en passant à la suivante, avec le temps passé.
- **Relecture ciblée** ([mask-r-cnn/audit_v2.py](mask-r-cnn/audit_v2.py)) : un modèle entraîné en validation
  croisée prédit chaque image sans l'avoir vue ; on relit celles où il contredit fortement l'annotation, où il voit
  une relation non annotée, les `incertain` et les skateboards `sur_arret`. Sur 135 images relues : 105 inchangées,
  21 passées en inutilisables, 9 modifiées. L'annotation d'origine est conservée à côté de la relecture dans le
  fichier. Limite : relire d'après les désaccords du modèle peut rapprocher les labels de ses prédictions.
- **Seuils de taille** : sur la première annotation, 52 % des relations avec une personne de moins de 50 px
  étaient marquées `incertain`, et le modèle n'en classait correctement que 32 %. Ces paires ne sont pas
  annotables de façon fiable, donc on les ignore (personne < 50 px de haut, objet < 20 px).
- **Cohérence de l'annotateur** : une seule personne a annoté. L'outil permet de réannoter à l'aveugle une centaine
  d'images pour mesurer l'accord avec soi-même (`--controle 100`) ; cette mesure n'a pas encore été faite.

Les annotations sont dans [data/annotations_v2.json](data/annotations_v2.json) : pour chaque image, les relations
(identifiants des annotations COCO de la personne et de l'objet, et label fin). Les boîtes et les masques ne sont
pas dupliqués : `dataset_generation/prepare_v2.py` les récupère dans les annotations COCO (`data/coco_subset.json`,
non versionné) et télécharge les images.

<details>
<summary>Format d'une entrée</summary>

```json
"000000132141": {
  "statut": "annotee",
  "paires": [
    {"personne": 1228628, "objet": 638501,  "label": "sur_mouvement"},
    {"personne": 1236681, "objet": 127438,  "label": "sur_mouvement"},
    {"personne": 1300039, "objet": 1859781, "label": "incertain"}
  ],
  "commentaire": "",
  "duree_s": 18.6,
  "date": "2026-12-03T15:25:09"
}
```

`personne` et `objet` sont les identifiants d'annotation COCO (boîte `[x, y, largeur, hauteur]` en pixels et
polygones du masque dans `coco_subset.json`). Une image relue garde ses champs `paires_avant_relecture` et
`statut_avant_relecture`. `statut` vaut `annotee` ou `inutilisable`.
Le dataset de la v1 (une paire par image, masques compressés) reste dans [data/dataset.json](data/dataset.json).

</details>

## Architecture

```mermaid
flowchart LR
    I[Image] --> M["Mask R-CNN R50-FPN<br/>pré-entraîné COCO, gelé"]
    I --> K["Keypoint R-CNN<br/>pré-entraîné COCO, gelé"]
    M -- "boîtes personnes, vélos,<br/>skateboards (score > 0,5)" --> R["RoIAlign 7×7<br/>sur la FPN"]
    R -- "[N_h, 256, 7, 7]" --> H["CNN personne<br/>256 → 128 → 32 → 8"]
    R -- "[N_o, 256, 7, 7]" --> O["CNN objet<br/>256 → 128 → 32 → 8"]
    M -- "masques personne et objet<br/>dans la boîte d'union, 2×32×32" --> MC["petit CNN<br/>→ 512"]
    K -- "17 keypoints" --> PO["pose relative à la personne<br/>et à l'objet → 64"]
    G["14 features géométriques<br/>tailles, centres, distance, IoU"] --> P
    H --> P["toutes les paires N_h × N_o<br/>392 + 392 + 14 + 512 + 64 = 1374"]
    O --> P
    MC --> P
    PO --> P
    P --> C["MLP 1374 → 128 → 3"]
    C --> S["not concerned / using / passif"]
    S --> N["seuils de taille<br/>suppression des paires en double"]
```

- **Détection** : Mask R-CNN de torchvision (poids COCO), entièrement gelé. On garde les personnes, vélos et
  skateboards détectés avec un score > 0,5.
- **Features visuelles** : RoIAlign multi-échelle sur la FPN pour chaque boîte, puis un petit CNN séparé pour les
  personnes et pour les objets (l'interaction est asymétrique), aplati en 392 valeurs.
- **Masques de la paire** : les masques de la personne et de l'objet, rééchantillonnés dans la boîte qui englobe
  la paire. Ils donnent la disposition fine (jambes de part et d'autre du cadre, pieds sur la planche) que les
  boîtes ne voient pas.
- **Pose** : les 17 keypoints de la personne (Keypoint R-CNN), exprimés relativement à sa boîte et à celle de
  l'objet, avec leur confiance. Si la personne n'est pas retrouvée par Keypoint R-CNN, un indicateur le signale
  (c'est le cas de 83 personnes détectées sur 4500 dans le cache de la v1).
- **Features géométriques** (14 par paire, boîtes normalisées) : tailles, centres, vecteur et distance entre les
  centres, rapport des tailles, IoU.
- **Classification** : un MLP classe chaque paire en 3 classes. La classe *not concerned* permet au modèle de
  désigner lui-même les paires en relation parmi toutes les combinaisons.
- **Entraînement** : chaque paire détectée est appariée aux relations annotées (IoU > 0,5 sur les deux boîtes et
  même type d'objet) et reçoit la classe de sa relation ; les autres paires sont *not concerned* ; les relations
  `incertain` et les paires trop petites sont ignorées dans la loss. Entropie croisée pondérée `[0,1 ; 0,5 ; 2,0]`,
  Adam (lr 5e-4), batch de 4 images, 50 epochs au plus, epoch choisie sur le F1 des relations en validation.
- **Sortie** : seuils de taille, puis suppression des paires en double (deux paires dont la personne et l'objet se
  recouvrent à plus de 80 % : on garde la plus probable).

Code : [mask_rcnn.py](mask-r-cnn/mask_rcnn.py) (modèle et extraction des features),
[hoi_head.py](mask-r-cnn/hoi_head.py) (tête HOI), [pair_utils.py](mask-r-cnn/pair_utils.py) (post-traitement),
[train_v2.py](mask-r-cnn/train_v2.py) (entraînement et évaluation).
Détail du fonctionnement de Mask R-CNN et du branchement de la tête : [docs/fonctionnement_mask_rcnn.md](docs/fonctionnement_mask_rcnn.md).

## Démarrage rapide

Tout tourne sur CPU. Les commandes sont à lancer depuis la racine du repo.

### Avec Docker (recommandé)

```bash
git clone https://github.com/BastienBeg/HOI-interactions_pietons.git
cd HOI-interactions_pietons
docker build -t hoi-pietons .

# Démo en ligne de commande sur les images d'exemple -> images annotées dans outputs/
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD":/workspace hoi-pietons \
    python mask-r-cnn/demo.py examples/*.jpg --out outputs

# Interface web, puis ouvrir http://localhost:7860
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -p 7860:7860 -v "$PWD":/workspace hoi-pietons \
    python mask-r-cnn/app.py
```

Au premier lancement, torchvision télécharge les poids COCO de Mask R-CNN (170 Mo) et de Keypoint R-CNN (226 Mo),
mis en cache dans `.cache/`. Ensuite, l'analyse d'une image prend environ 3 s sur un CPU à 16 cœurs (mesuré sur
3 images).
Le repo contient aussi une configuration [devcontainer](.devcontainer/devcontainer.json) pour VS Code.

### Sans Docker

Python 3.12 :

```bash
python -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2  # version CPU
pip install -r requirements.txt
python mask-r-cnn/demo.py examples/*.jpg --out outputs
```

### Annoter, réentraîner et évaluer

```bash
python dataset_generation/prepare_v2.py      # annotations COCO (242 Mo) et images (~490 Mo) -> data/
python mask-r-cnn/cache_v2.py                # Mask R-CNN et Keypoint R-CNN, une seule passe (~1 h sur CPU)

# validation croisée (3 répétitions par défaut) : tête de base, puis masques + pose, puis tableau comparatif
python mask-r-cnn/train_v2.py
python mask-r-cnn/train_v2.py --config mask-r-cnn/configs/a3/masques_pose.json
python mask-r-cnn/train_v2.py --compare

# modèle final -> model/hoi_head_v2.pth et model/hoi_head_v2.json
python mask-r-cnn/train_v2.py --final --config mask-r-cnn/configs/a3/masques_pose.json \
    --exclude mask-r-cnn/configs/demo_images.json
```

Le fichier `.json` écrit à côté des poids contient la configuration de la tête et des post-traitements ; la démo le
lit pour reconstruire le même modèle. L'outil d'annotation et la relecture sont décrits dans le
[guide d'annotation](docs/guide_annotation.md). Les scripts de la v1 (`cache_features.py`, `train_head.py`,
`run_seeds.py`) fonctionnent toujours sur `data/dataset.json`.

## Limites et pistes

- **Classe *passif*** : c'est le point faible. F1 de 53,5 contre 84,0 pour *using*, avec seulement 230 relations
  *passif* dans le dataset ; précision et rappel de cette classe tournent autour de 54 %.
- **Pas de supériorité démontrée sur un modèle publié** : UPT, utilisé sans adaptation, fait aussi bien que notre
  modèle (F1 de 67,4 à 71,2 selon son seuil, contre 68,8 ; 68,9 avec un seuil réglé), et mieux sur le skateboard et
  sur *passif* ([comparaison](#baselines-et-référence-externe-upt)). L'apport du travail est la tâche, le dataset et
  l'évaluation, plus qu'un gain de performance sur l'état de l'art.
- **Vélo plus difficile que skateboard** : F1 de 65,8 contre 68,7, et surtout 73,0 % d'exactitude sur les relations
  détectées contre 88,1 %. Distinguer un cycliste arrêté d'une personne qui pousse son vélo reste délicat.
- **Détection** : 5,5 % des relations *using* ou *passif* (au-dessus des seuils de taille) ne sont pas détectées
  par Mask R-CNN (skateboard vu du dessus ou de profil, objet très petit) ; la tête ne peut alors rien prédire.
- **Fausses détections et relations parasites** : la tête fait confiance aux détections de Mask R-CNN. Ci-dessous à
  gauche, un « vélo » détecté à tort (le blob orange) reçoit 92 % de *passif*. À droite, une relation à 52 % relie le
  skateur à une planche très éloignée.
- **Annotation** : un seul annotateur, accord avec soi-même non mesuré, quelques cas ambigus restants (skateur
  assis à côté de sa planche, cycliste à califourchon). Les paires de petite taille sont ignorées plutôt que prédites.
- **Taille des données** : 988 images ; la meilleure epoch arrive tôt et la tête sur-apprend ensuite (l'epoch
  retenue du modèle final est la 14e sur 50).

| Fausse détection d'un vélo | Relation parasite |
|---|---|
| ![](docs/images/skate_passif.jpg) | ![](docs/images/multi_129648.jpg) |

Pistes : adapter UPT à nos données pour une comparaison à armes égales, mesurer la cohérence de l'annotateur, annoter davantage d'exemples *passif*, fine-tuning partiel de Mask R-CNN
(les détections manquées et les fausses détections viennent de lui), évaluer la branche « boîte d'union », puis
déployer la démo en ligne.

## Structure du repo

```
├── mask-r-cnn/
│   ├── mask_rcnn.py          # Mask R-CNN + extraction des features RoI, des masques de paires et de la pose
│   ├── hoi_head.py           # tête HOI (CNN personne / objet, géométrie, masques, pose, MLP)
│   ├── pair_utils.py         # seuils de taille et suppression des paires en double
│   ├── cache_v2.py           # pré-calcul des sorties des réseaux gelés (dataset v2)
│   ├── train_v2.py           # entraînement, validation croisée, modèle final (dataset v2)
│   ├── audit_v2.py           # liste de relecture des annotations
│   ├── baselines_simples.py  # baselines sans apprentissage (toutes using, recouvrement des boîtes)
│   ├── baseline_upt.py       # évaluation de UPT (modèle publié) sur nos données, sans entraînement
│   ├── inference.py          # prédiction et affichage
│   ├── demo.py, app.py       # démo en ligne de commande et interface Gradio
│   ├── cache_features.py, cache_extra.py, train_head.py, run_seeds.py, cv_eval.py,
│   │   audit_labels.py, compare_experiences.py   # pipeline et expériences de la v1
│   ├── configs/, results/    # configurations et résultats (v1 et v2)
│   └── fonctionnement_mask_rcnn/   # exploration de l'architecture Mask R-CNN
├── dataset_generation/       # annotation v2, préparation des données, outil de la v1
├── data/                     # annotations_v2.json (v2), dataset.json (v1)
├── model/                    # hoi_head_v2.pth + .json (3,5 Mo), hoi_head.pth (v1)
├── examples/                 # images d'exemple (COCO, licences CC)
├── docs/                     # guide d'annotation, notes d'architecture, images du README, scripts du GIF et de la bannière
└── archive/                  # rapport de 2025, ancien pipeline, phase de perception Detectron2
```

## Contexte et crédits

Projet réalisé en 2025 dans le cadre d'une TX (projet de recherche d'un semestre) à l'UTC, par
**Bastien Béghin** et **Oscar Letulier**, encadré par **Julien Moreau** (enseignant-chercheur, laboratoire Heudiasyc).
Le projet est parti d'un besoin de perception pour un véhicule autonome (association Utonome) avant de se
recentrer sur la détection d'interactions ; cette première phase (segmentation panoptique avec Detectron2,
nœud ROS 2) est archivée dans [archive/perception_detectron2/](archive/perception_detectron2/).
Le code a été repris en 2026 par Bastien Béghin : correction du bug de batch, entraînement sur cache, nouveau
protocole d'évaluation, démo, puis nouvelle définition des classes, annotation de toutes les relations,
masques et pose.

Images : [MS-COCO](https://cocodataset.org) (annotations sous licence CC BY 4.0, images sous la licence Flickr
de chaque photo). Code sous licence MIT (voir [LICENSE](LICENSE)).

---

## English summary

Human-object interaction (HOI) detection built on top of Mask R-CNN. A frozen COCO-pretrained Mask R-CNN
(torchvision, R50-FPN) detects people, bicycles and skateboards; a lightweight HOI head (~866k parameters)
classifies every (person, object) pair as *using* (the person is on the object), *passive* (walking with it,
holding it, standing next to it) or *not concerned*, and returns all the relations of an image. The head combines
RoIAlign features of the person and the object, geometric features, the masks of the pair and the person's pose
(frozen Keypoint R-CNN).

The model is trained on a custom dataset of 988 COCO images and 1,236 relations, annotated with a purpose-built tool
and a written guideline, then partly re-reviewed where a cross-validated model strongly disagreed with the labels.
Because the detectors are frozen, their outputs are cached once, which makes training the head fast on CPU.
In 5-fold cross-validation (3 repetitions, per-relation evaluation), adding masks and pose to the baseline head
improves the relation F1 from 62.2 to 68.8 (+6.6 points; +5.8, +8.6 and +5.3 over the three repetitions).
The weakest class is *passive* (F1 53.5, 230 examples). A ladder of baselines (a box-overlap rule: 36.4; a head
on box geometry only: 53.4; the image-based baseline head: 62.2) frames this gain. Used as-is, without any training on
our data, UPT (a published model pre-trained on HICO-DET, with our verb-to-class mapping) reaches an F1 of 67.4 at its
default threshold and 71.2 at the best threshold (tuned on these same images; tuning ours gives 68.9): comparable,
with different strengths (UPT is better on skateboards and on the *passive* class). A command-line demo and a Gradio web app run on CPU in
Docker (see *Démarrage rapide*).

Semester research project at UTC, by Bastien Béghin and Oscar Letulier, supervised by Julien Moreau (Heudiasyc lab).
