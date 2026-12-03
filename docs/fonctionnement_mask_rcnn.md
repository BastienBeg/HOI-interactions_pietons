# Fonctionnement de Mask R-CNN et branchement de la tête HOI

Notes d'analyse de l'implémentation torchvision de Mask R-CNN (`maskrcnn_resnet50_fpn`), écrites pour
savoir où récupérer les informations utiles à la tête HOI. Le script d'exploration correspondant est
[mask-r-cnn/fonctionnement_mask_rcnn/fonctionnement_mask_rcnn.py](../mask-r-cnn/fonctionnement_mask_rcnn/fonctionnement_mask_rcnn.py),
et la liste détaillée des couches est dans l'annexe
[annexe_mask_rcnn.pdf](../mask-r-cnn/fonctionnement_mask_rcnn/annexe_mask_rcnn.pdf).

## Entrées et sorties

**Entrée** : une liste de tenseurs `[3, H, W]` normalisés entre 0 et 1 (les images peuvent avoir des tailles différentes).

En entraînement, le modèle attend aussi une liste de cibles (une par image) :

- `boxes` (`FloatTensor[N, 4]`) : boîtes au format `[x1, y1, x2, y2]`, avec `0 <= x1 < x2 <= W` et `0 <= y1 < y2 <= H` ;
- `labels` (`Int64Tensor[N]`) : classe de chaque boîte ;
- `masks` (`UInt8Tensor[N, H, W]`) : masque binaire de chaque instance.

**Sortie** (en inférence) : une liste de dictionnaires, un par image :

- `boxes` (`FloatTensor[N, 4]`) : boîtes prédites `[x1, y1, x2, y2]`, en pixels de l'image d'origine ;
- `labels` (`Int64Tensor[N]`) : classes prédites (labels COCO : 1 personne, 2 vélo, 41 skateboard...) ;
- `scores` (`Tensor[N]`) : score de chaque détection ;
- `masks` (`FloatTensor[N, 1, H, W]`) : masques « doux » entre 0 et 1, à seuiller (en général à 0,5).

## Forward pass d'une image

```
Image : tensor[3, H, W]
   │
   ▼
transform()        redimensionnement (petit côté à 800 px), normalisation, regroupement en batch
   │
   ▼
Backbone (ResNet-50 + FPN)
   → features : dict de 4 niveaux '0'..'3' (+ 'pool'), 256 canaux chacun,
     de résolution décroissante (1/4, 1/8, 1/16, 1/32 de l'image redimensionnée)
   │
   ▼
RPN (Region Proposal Network)
   → proposals : ~1000 boîtes candidates par image
   │
   ▼
RoI Align   (projette les features de la FPN sur chaque proposal, à taille fixe)
   │
   ├──▶ box head  → [N, 1024] → box predictor → classe + ajustement de la boîte
   │
   └──▶ mask head → [N, 256, 14, 14] → mask predictor → [N, num_classes, 28, 28]
   │
   ▼
Post-traitement   seuil de score, NMS, retour aux dimensions de l'image d'origine
   │
   ▼
Sortie : boxes, labels, scores, masks
```

### Box head

Un `MultiScaleRoIAlign` projette les features de la FPN sur les proposals du RPN : pour chaque proposal,
il choisit le niveau de la FPN adapté à sa taille et en extrait une grille `[256, 7, 7]`.
On obtient donc `[N_proposals, 256, 7, 7]`.

Un MLP aplatit ces features (`[N, 256 × 7 × 7] = [N, 12544]`) et les réduit à `[N, 1024]`.
Le *Fast R-CNN predictor* prédit ensuite, pour chaque région, sa classe et l'ajustement précis de sa boîte.

### Mask head

Après la box head, les détections restantes passent par un second `MultiScaleRoIAlign` (sortie 14×14),
appliqué uniquement sur les boîtes finales. Pour chaque région, la mask head propose un masque par classe ;
en post-traitement, on ne garde que celui de la classe prédite.

## Branchement de la tête HOI

La tête HOI a besoin, pour chaque personne et chaque objet détectés, de features visuelles et de la boîte.
Les sorties standard de Mask R-CNN ne donnent pas les features : il faut donc refaire le forward étape par
étape (`transform`, `backbone`, `rpn`, `roi_heads`) pour garder la sortie de la FPN, puis :

1. filtrer les détections (score > 0,5) pour garder les personnes, vélos et skateboards ;
2. repasser un `MultiScaleRoIAlign` (sortie 7×7, comme la box head) sur ces boîtes finales, ce qui donne
   `[N_h, 256, 7, 7]` pour les personnes et `[N_o, 256, 7, 7]` pour les objets ;
3. donner ces features et les boîtes (normalisées entre 0 et 1) à la tête HOI.

Deux points d'attention, qui étaient la source d'un bug dans la première version du code :

- les boîtes passées au RoIAlign doivent être dans le **repère de l'image redimensionnée** (celui des features),
  donc avant le post-traitement, avec `images.image_sizes` comme tailles d'image ;
- le RoIAlign attend **une liste de boîtes par image** du batch ; donner une seule liste revient à tout prendre
  sur la carte de features de la première image.

Implémentation : `MaskRCNNWithHOI.extract_features` dans [mask-r-cnn/mask_rcnn.py](../mask-r-cnn/mask_rcnn.py).

### Tête HOI

Pour chaque paire (personne, objet), on veut 3 logits : `{0 : not concerned, 1 : using, 2 : passif}`.

- **Features visuelles** : un CNN par type d'entité (personne / objet), car l'interaction est asymétrique :
  `[256, 7, 7]` → conv 3×3 → `[128, 7, 7]` → `[32, 7, 7]` → `[8, 7, 7]` → aplati en 392 valeurs.
- **Paires** : produit cartésien des N_h personnes et N_o objets, soit N_h × N_o paires.
- **Features géométriques** (14 par paire) : largeur et hauteur des deux boîtes, leurs centres, vecteur et distance
  entre les centres, rapport des tailles, IoU.
- **Classifieur** : MLP `[392 + 392 + 14 = 798]` → 128 → 3.

Implémentation : [mask-r-cnn/hoi_head.py](../mask-r-cnn/hoi_head.py).

## Entraînement

**Cibles** : le dataset donne une paire personne / objet annotée par image, avec le label *using* ou *passif*.
La tête HOI sort un vecteur de logits pour chacune des N_h × N_o paires. On retrouve parmi les paires détectées
celle qui correspond à l'annotation (IoU > 0,5 entre boîtes prédites et annotées, pour la personne et pour l'objet) :
elle reçoit le label annoté (1 ou 2), toutes les autres paires reçoivent 0 (*not concerned*).

**Perte et optimiseur** : entropie croisée (problème à 3 classes) sur les logits `[N_paires, 3]` et les cibles
`[N_paires]`. La classe *not concerned* étant largement majoritaire, la perte est pondérée par classe.
Optimiseur Adam.

**Boucle** : Mask R-CNN reste en mode `eval` et gelé (il n'est pas entraîné, et on n'a pas de cibles adaptées) ;
seule la tête HOI est en mode `train`. Comme les sorties de Mask R-CNN sont alors identiques à chaque epoch,
elles sont calculées une seule fois et mises en cache
([cache_features.py](../mask-r-cnn/cache_features.py)), puis la tête est entraînée sur ce cache
([train_head.py](../mask-r-cnn/train_head.py)).
