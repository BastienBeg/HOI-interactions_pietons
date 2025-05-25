
# Plan d'attaque

1. Explorer et visualiser d'architecture de mask rcnn
2. Lister des méthodes d'implémentation de l'architecture
3. Tester d'en implémenter une -> (modifier le modèle + fonction d'entrainement)

# Architecture MASK R-CNN

## Input 

List de tenseur normé (0 to 1) de dimension [3, H, W]

During training, the model expects both the input tensors and targets (list of dictionary), containing:
- boxes (``FloatTensor[N, 4]``): the ground-truth boxes in ``[x1, y1, x2, y2]`` format, with   ``0 <= x1 < x2 <= W`` and ``0 <= y1 < y2 <= H``.
- labels (Int64Tensor[N]): the class label for each ground-truth box
- masks (UInt8Tensor[N, H, W]): the segmentation binary masks for each instance

## Output 

Le modèle retourne le résultat sous forme de : List[Dict[Tensor]]
tel que :
- boxes (``FloatTensor[N, 4]``): the predicted boxes in ``[x1, y1, x2, y2]`` format, with  ``0 <= x1 < x2 <= W`` and ``0 <= y1 < y2 <= H``.
- labels (Int64Tensor[N]): the predicted labels for each image
- scores (Tensor[N]): the scores or each prediction
- masks (UInt8Tensor[N, 1, H, W]): the predicted masks for each instance, in 0-1 range. In order to obtain the final segmentation masks, the soft masks can be thresholded, generally with a value of 0.5 (mask >= 0.5)

## Forward pass d'une image

Input image: tensor[3, H, W]
   │
   ▼
transform()
   │
   ▼
Backbone (ResNet + FPN)
   → features: dict[str → [B, 256, 200, 200]] (où B correspond aux différentes échelle de collecte de feautures : 0, 1, 2, 3)
   │
   ▼
RPN
   → proposals: Tensor[N_proposals, 4]
   │
   ▼
RoI Align (pour chaque proposal va adapter les outputs du rpn et du backbone pour les besoins des têtes)
   │
   ├──▶ box_head → [B*N, 1024] → box_predictor → [B*N, num_classes + bbox_deltas]
   │
   └──▶ mask_head → [B*N, 256, 14, 14] → mask_predictor → [B*N, num_classes, 28, 28]
   │
   ▼
Postprocessing (thresholds, NMS, resize)
   │
   ▼
Output: boxes, scores, labels, masks

## Boxe head

Un MultiScaleRoIAlign va projeter les features maps sur les proposal du RPN soit ( [1000,4] et [256,200,200] )-> [1000,256,7,7]

Puis un MLP va concaténer les feautures map de chaque proposal, donc [1000,256,7,7] -- flatten --> [1000,12544] Puis le réduire avec un autre MLP : [1000,12544] -> [1000,1024]

Ensuite un Fast R-CNN prédictor va récupérer les features compréssés de chaque régions [1000,1024] et pour chaque régions prédire la classe et la boxe exacte

## Mask head
Après le traitement des régions par la boxe head, les detections restante sont envoyés à un autre MultiScalRoiAlign qui va, uniquement pool les roi pour des bbox des detections. Ensuite pour chaque roi il va proposer un masque par classe possible. Enfin, en post traitement on gardera que le masque lié à la classe prédite pour chaque RoI. 

# HOI Head

## Entré

Les features (humains + objets) et les boxes (humains + objets)
cela nécéssite de surchargé la classe maskrcnn

On prend les features en [N_humain,256,7,7], [N_objet, 256,7,7], [N_humain,4], [N_objet,4]


## Sortie souhaité 

Il faut une classification pour chaque pair détecté entre humain et objets chaque paire aura un logit sur (using, passif, non concerné)

## Inférence

### Idée générale
- compute des features spatiales (position du centre, largeur, hauteur au minimum)
- énumérer les paires
- compute les features sur les paires
- classer les paires (3 classes)


# Brouillon 

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class HOIHead(nn.Module):
    def __init__(self, geom_dim=10, hidden_dim=64, out_classes=3):
        super().__init__()

        # Réduction CNN des features humains : [256, 7, 7] → [32]
        self.human_cnn = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))  # [32, 1, 1]
        )

        # Réduction CNN des features objets : [256, 7, 7] → [32]
        self.object_cnn = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))  # [32, 1, 1]
        )

        # MLP pour classifier [32 + 32 + geom_dim] → [out_classes]
        self.classifier = nn.Sequential(
            nn.Linear(32 + 32 + geom_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_classes)
        )

    def forward(self, human_feats, object_feats, geom_feats):
        """
        Inputs:
        - human_feats: tensor [N, 256, 7, 7]
        - object_feats: tensor [N, 256, 7, 7]
        - geom_feats: tensor [N, geom_dim]

        Output:
        - logits: [N, out_classes]
        """
        h = self.human_cnn(human_feats).view(human_feats.size(0), -1)  # [N, 32]
        o = self.object_cnn(object_feats).view(object_feats.size(0), -1)  # [N, 32]
        x = torch.cat([h, o, geom_feats], dim=1)  # [N, 74+]
        return self.classifier(x)

```
