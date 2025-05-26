


# Plan d'attaque

1. Explorer et visualiser d'architecture de mask rcnn
2. Lister des méthodes d'implémentation de l'architecture
3. Tester d'en implémenter une -> (modifier le modèle + fonction d'entrainement)

# Task list

- [x] Trouver un moyen d'extraire proprement les rois des humain et objet de mask rcnn
- [x] Connecter la tête HoI à Mask R-CNN
- [ ] mettre en place un moyen d'entrainer la tête en 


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

Il faut une classification pour chaque pair détecté entre humain et objets chaque paire aura un logit sur (using, passif, non concerné) ainsi que les paires de boxes correspondantes à chaque logit
On map à {0 : not_concerned, 1 : Using, 2 : Passif}

## Inférence

- Embeding des human et object features en utilisant des CNN pour passer de [256,7,7] -> [128,7,7] -> [32,7,7] -> Average pooling -> [32,1,1]
- Génération des paires
- calcul des métriques géométrique pour chaque paire de boxe avec 14 features pour au final avoir pour chaque paire une tenseur [32+32+14] soit au total un tenseur [N_paires, 78]
- Passage des paires embeded dans un classifieur pour avoir en sortie [N_paires, 3]

# Entrainement 

## Fonction de perte et optimizer

On a un problème multiclasse à n_classes = 3, on va donc utiliser la fonction de perte  : CrossEntropyLoss adapté à un problème de perte multiclasse. 
Elle prend en argument, les logit de l'output [N_paires, 3], et une liste des indices correspondant à la bonne classe donc [N_paire, 1] avec le maping : {0 : not_concerned, 1 : Using, 2 : Passif}

On choisi l'optimiser ADAM (généralement bon, on pourrait faire des recherche plus poussées pour en trouver un plus adapté)
## Calcul des target

Notre jeu de donnée correspond à une paire de boxe Humain/Objet avec un label Using passif 

Or la sortie de la tête HOI correspond plutôt à un tenseur [N_paires, 3] et les boxes associer, on doit créer la target avec la bonne paires à 1 ou 2, et les autres à 0. 

Il faut donc retrouver la paire de l'output qui corresponde à notre annotation. Pour cela on va prendre toute les boxes de l'output et comparer le taux de recouvrement de l'aire avec notre boxe target. Ensuite met la veuleur à l'indice correspondant à A ou 2 selon l'annotation, puis les autres à 0 

## Boucle d'entrainement

Tout d'abord il faut mettre "maskrcnn" en mode eval car on ne cherche pas à l'entrainer et que l'on a de toute facon pas de target approprié. Il faut par contre passer notre tête HOI en train.

Dans la boucle on va d'abord procéder au *forward pass* pour obtenir l'output de notre model. Ensuite on va calculer la perte entre les résultats obtenus et les targets calculées à partir des annotations, et ce, pour chaque images. On obtient donc la *loss_hoi*

On calcul ensuite les gradients avec la back propagation

On actualise ensuite les poids de notre modèle dans la directions des gradients calculés, d'un montant du learning rate

# Brouillons

## Basique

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

## Gestion des paires + geom feats

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class HOIHead(nn.Module):
    def __init__(self, geom_dim=14, hidden_dim=64, out_classes=3):
        super().__init__()

        # Réduction CNN pour les features humains
        self.human_cnn = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))  # [32, 1, 1]
        )

        # Réduction CNN pour les features objets
        self.object_cnn = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))  # [32, 1, 1]
        )

        # Classifieur
        self.classifier = nn.Sequential(
            nn.Linear(32 + 32 + geom_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_classes)
        )

    def compute_pair_geometry(self, h_boxes, o_boxes):
        """
        Calcule les features géométriques entre toutes les paires humaines-objets.
        """
        # Produit cartésien : N_h x N_o paires
        N_h, N_o = h_boxes.shape[0], o_boxes.shape[0]

        h_boxes_exp = h_boxes.unsqueeze(1).expand(-1, N_o, -1)  # [N_h, N_o, 4]
        o_boxes_exp = o_boxes.unsqueeze(0).expand(N_h, -1, -1)  # [N_h, N_o, 4]

        h_boxes_flat = h_boxes_exp.reshape(-1, 4)  # [N_paires, 4]
        o_boxes_flat = o_boxes_exp.reshape(-1, 4)

        return self._compute_geom_feats(h_boxes_flat, o_boxes_flat)

    def _compute_geom_feats(self, h_boxes, o_boxes):
        # Même code que précédemment pour 14 features
        x1h, y1h, x2h, y2h = h_boxes[:, 0], h_boxes[:, 1], h_boxes[:, 2], h_boxes[:, 3]
        x1o, y1o, x2o, y2o = o_boxes[:, 0], o_boxes[:, 1], o_boxes[:, 2], o_boxes[:, 3]

        wh = torch.stack([x2h - x1h, y2h - y1h], dim=1)
        wo = torch.stack([x2o - x1o, y2o - y1o], dim=1)

        ch = torch.stack([(x1h + x2h) / 2, (y1h + y2h) / 2], dim=1)
        co = torch.stack([(x1o + x2o) / 2, (y1o + y2o) / 2], dim=1)

        delta_c = co - ch
        dist_centers = torch.norm(delta_c, dim=1, keepdim=True)
        wh_ratio = wo / (wh + 1e-6)

        inter_x1 = torch.max(x1h, x1o)
        inter_y1 = torch.max(y1h, y1o)
        inter_x2 = torch.min(x2h, x2o)
        inter_y2 = torch.min(y2h, y2o)
        inter_w = torch.clamp(inter_x2 - inter_x1, min=0)
        inter_h = torch.clamp(inter_y2 - inter_y1, min=0)
        inter_area = inter_w * inter_h
        area_h = (x2h - x1h) * (y2h - y1h)
        area_o = (x2o - x1o) * (y2o - y1o)
        union = area_h + area_o - inter_area + 1e-6
        iou = inter_area / union

        return torch.cat([wh, wo, ch, co, delta_c, dist_centers, wh_ratio, iou.unsqueeze(1)], dim=1)

    def forward(self, h_feats, o_feats, h_boxes, o_boxes):
        """
        Inputs :
        - h_feats : [N_h, 256, 7, 7]
        - o_feats : [N_o, 256, 7, 7]
        - h_boxes : [N_h, 4] (x1, y1, x2, y2) normalisées
        - o_boxes : [N_o, 4]

        Output :
        - logits : [N_h * N_o, 3] scores HOI
        """
        N_h, N_o = h_feats.shape[0], o_feats.shape[0]

        # Réduction CNN → [N_h, 32] et [N_o, 32]
        h_emb = self.human_cnn(h_feats).squeeze(-1).squeeze(-1)  # [N_h, 32]
        o_emb = self.object_cnn(o_feats).squeeze(-1).squeeze(-1)  # [N_o, 32]

        # Produit cartésien des embeddings : N_paires = N_h * N_o
        h_emb_exp = h_emb.unsqueeze(1).expand(-1, N_o, -1)  # [N_h, N_o, 32]
        o_emb_exp = o_emb.unsqueeze(0).expand(N_h, -1, -1)  # [N_h, N_o, 32]
        h_emb_flat = h_emb_exp.reshape(-1, 32)
        o_emb_flat = o_emb_exp.reshape(-1, 32)

        # Calcul des features géométriques pour chaque paire
        geom_feats = self.compute_pair_geometry(h_boxes, o_boxes)  # [N_h * N_o, geom_dim]

        # Concaténer tout : [N_paires, 32 + 32 + geom_dim]
        pair_features = torch.cat([h_emb_flat, o_emb_flat, geom_feats], dim=1)

        return self.classifier(pair_features)  # [N_paires, 3]

```