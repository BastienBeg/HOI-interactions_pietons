import torch
import torch.nn as nn
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
from torchvision.ops import MultiScaleRoIAlign, box_iou, roi_align
from typing import Dict, List, Optional
import hoi_head

# Labels COCO utilisés par torchvision
PERSON, BICYCLE, SKATEBOARD = 1, 2, 41
OBJECT_LABELS = (BICYCLE, SKATEBOARD)
HOI_CLASSES = {0: "not concerned", 1: "using", 2: "passif"}


def union_of_pairs(h_boxes, o_boxes):
    """Boîte englobante de chaque paire (personne, objet), dans l'ordre k = (k // N_o, k % N_o)."""
    h = h_boxes.repeat_interleave(len(o_boxes), dim=0)
    o = o_boxes.repeat(len(h_boxes), 1)
    return torch.cat([torch.minimum(h[:, :2], o[:, :2]), torch.maximum(h[:, 2:], o[:, 2:])], dim=1)


def pair_mask_maps(masks, h_idx, o_idx, boxes, size=32):
    """
    Masques (probabilités 0-1) de la personne et de l'objet de chaque paire, rééchantillonnés dans la boîte
    d'union de la paire : [N_paires, 2, size, size]. Donne la disposition spatiale fine (pieds sur la planche,
    jambes de part et d'autre du cadre...) que les boîtes seules ne voient pas.
    """
    n_pairs = len(h_idx) * len(o_idx)
    if n_pairs == 0:
        return torch.zeros(0, 2, size, size)
    union = union_of_pairs(boxes[h_idx], boxes[o_idx])
    hi = h_idx.repeat_interleave(len(o_idx))
    oi = o_idx.repeat(len(h_idx))
    out = []
    for idx in (hi, oi):
        rois = torch.cat([idx.unsqueeze(1).float(), union], dim=1)  # (indice du masque, x1, y1, x2, y2)
        out.append(roi_align(masks, rois, output_size=size, sampling_ratio=2, aligned=True))
    return torch.cat(out, dim=1)


def match_keypoints(person_boxes, kp_out, size):
    """Keypoints de chaque personne de Mask R-CNN : détection de Keypoint R-CNN de meilleure IoU (> 0,5)."""
    h, w = size
    kp = torch.zeros(len(person_boxes), 17, 3)
    found = torch.zeros(len(person_boxes), dtype=torch.bool)
    if len(person_boxes) and len(kp_out['boxes']):
        iou = box_iou(person_boxes, kp_out['boxes'])
        best, j = iou.max(dim=1)
        for i in range(len(person_boxes)):
            if best[i] > 0.5:
                pts = kp_out['keypoints'][j[i]]
                kp[i, :, 0] = pts[:, 0] / w
                kp[i, :, 1] = pts[:, 1] / h
                kp[i, :, 2] = kp_out['keypoints_scores'][j[i]]
                found[i] = True
    return kp, found


class MaskRCNNWithHOI(nn.Module):
    """
    Mask R-CNN (gelé, pré-entraîné COCO) + tête HOI entraînable.

    Le forward se fait en deux temps :
      1. extract_features : détections Mask R-CNN + features RoI (FPN) des personnes et des objets
      2. tête HOI : classification de chaque paire (personne, objet) en not concerned / using / passif

    L'étape 1 ne dépend pas des poids entraînés : elle peut être pré-calculée une fois
    (cf. cache_features.py) pour entraîner la tête HOI rapidement, y compris sur CPU.
    """

    def __init__(self, pretrained=True, score_thresh=0.5):
        super().__init__()

        weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
        self.maskrcnn = maskrcnn_resnet50_fpn(weights=weights)
        self.hoi_head = hoi_head.HOIHead()
        self.score_thresh = score_thresh

        # On gèle tous les poids de Mask R-CNN
        for param in self.maskrcnn.parameters():
            param.requires_grad = False

        # Même RoIAlign que la box head de Mask R-CNN, pour recalculer les features
        # sur les boîtes finales des personnes et des objets
        self.roi_align = MultiScaleRoIAlign(
            featmap_names=['0', '1', '2', '3'],  # Niveaux de la FPN
            output_size=7,
            sampling_ratio=2
        )

    def train(self, mode=True):
        # Mask R-CNN reste toujours en mode eval (gelé), seule la tête HOI change de mode
        super().train(mode)
        self.maskrcnn.eval()
        return self

    @torch.no_grad()
    def extract_features(self, images: List[torch.Tensor], with_masks: bool = True,
                         pair_extras: bool = False) -> List[Dict[str, torch.Tensor]]:
        """
        Passe Mask R-CNN sur les images et extrait, pour chaque image :
            - 'detections' : sortie standard de Mask R-CNN (boîtes en pixels de l'image d'origine)
            - 'h_feats' [N_h, 256, 7, 7], 'o_feats' [N_o, 256, 7, 7] : features RoI
            - 'h_boxes' [N_h, 4], 'o_boxes' [N_o, 4] : boîtes normalisées (x1, y1, x2, y2) dans [0, 1]
            - 'o_labels' [N_o] : 2 (vélo) ou 41 (skateboard)
            - 'h_det_idx' [N_h], 'o_det_idx' [N_o] : indices correspondants dans 'detections'
        Avec pair_extras=True (impose with_masks), pour chaque paire k = (k // N_o, k % N_o) :
            - 'union_feats' [N_h * N_o, 256, 7, 7] : features RoI de la boîte englobant la personne et l'objet
            - 'pair_masks' [N_h * N_o, 2, 32, 32] : masques de la personne et de l'objet dans cette boîte
        """
        with_masks = with_masks or pair_extras
        original_sizes = [tuple(img.shape[-2:]) for img in images]

        image_list, _ = self.maskrcnn.transform(images)
        features = self.maskrcnn.backbone(image_list.tensors)
        proposals, _ = self.maskrcnn.rpn(image_list, features)

        # Les masques ne servent qu'à l'affichage : on peut sauter la mask head (gain de temps)
        roi_heads = self.maskrcnn.roi_heads
        mask_pool = roi_heads.mask_roi_pool
        if not with_masks:
            roi_heads.mask_roi_pool = None
        try:
            detections, _ = roi_heads(features, proposals, image_list.image_sizes)
        finally:
            roi_heads.mask_roi_pool = mask_pool

        # Sélection des personnes et des objets d'intérêt (boîtes dans le repère de l'image redimensionnée)
        h_boxes, o_boxes, o_labels, h_idx, o_idx = [], [], [], [], []
        for det in detections:
            keep = det['scores'] > self.score_thresh
            is_person = keep & (det['labels'] == PERSON)
            is_object = keep & ((det['labels'] == BICYCLE) | (det['labels'] == SKATEBOARD))
            # indices dans les détections, pour retrouver les masques à l'affichage
            h_idx.append(is_person.nonzero().flatten())
            o_idx.append(is_object.nonzero().flatten())
            h_boxes.append(det['boxes'][is_person])
            o_boxes.append(det['boxes'][is_object])
            o_labels.append(det['labels'][is_object])

        # RoIAlign : une liste de boîtes par image, dans le même repère que les features
        h_feats = self.roi_align(features, h_boxes, image_list.image_sizes).split([len(b) for b in h_boxes])
        o_feats = self.roi_align(features, o_boxes, image_list.image_sizes).split([len(b) for b in o_boxes])

        if pair_extras:
            union_boxes = [union_of_pairs(h, o) for h, o in zip(h_boxes, o_boxes)]
            union_feats = self.roi_align(features, union_boxes, image_list.image_sizes).split(
                [len(b) for b in union_boxes])

        detections = self.maskrcnn.transform.postprocess(detections, image_list.image_sizes, original_sizes)

        results = []
        for i, (h, w) in enumerate(image_list.image_sizes):
            scale = torch.tensor([w, h, w, h], dtype=torch.float32, device=h_boxes[i].device)
            results.append({
                'detections': detections[i],
                'h_feats': h_feats[i],
                'o_feats': o_feats[i],
                'h_boxes': h_boxes[i] / scale,
                'o_boxes': o_boxes[i] / scale,
                'o_labels': o_labels[i],
                'h_det_idx': h_idx[i],
                'o_det_idx': o_idx[i],
            })
            if pair_extras:
                results[-1]['union_feats'] = union_feats[i]
                results[-1]['pair_masks'] = pair_mask_maps(detections[i]['masks'], h_idx[i], o_idx[i],
                                                           detections[i]['boxes'])
        return results

    def predict_pairs(self, h_feats, o_feats, h_boxes, o_boxes, o_labels) -> Optional[Dict[str, torch.Tensor]]:
        """
        Applique la tête HOI sur toutes les paires (personne, objet) d'une image.
        Renvoie None s'il n'y a aucune personne ou aucun objet.
        """
        if len(h_feats) == 0 or len(o_feats) == 0:
            return None
        hoi_logits, pair_boxes = self.hoi_head(h_feats.float(), o_feats.float(), h_boxes, o_boxes)
        hoi_probs = torch.softmax(hoi_logits, dim=1)
        # Les paires sont ordonnées personne par personne : paire k = (k // N_o, k % N_o)
        pair_object_labels = o_labels.repeat(len(h_feats))
        # Paire principale : celle qui a la plus forte probabilité "using" ou "passif"
        main_idx = hoi_probs[:, 1:].max(dim=1).values.argmax()
        return {
            'hoi_logits': hoi_logits,
            'hoi_probs': hoi_probs,
            'pair_boxes': pair_boxes,
            'pair_object_labels': pair_object_labels,
            'main_pair_idx': main_idx,
            'object_class': pair_object_labels[main_idx],
        }

    def forward(self, images: List[torch.Tensor]) -> List[Dict[str, torch.Tensor]]:
        """
        Renvoie, pour chaque image, les détections de Mask R-CNN complétées par :
        'hoi_logits' [N_paires, 3], 'hoi_probs' [N_paires, 3], 'pair_boxes' [N_paires, 8] (normalisées),
        'pair_object_labels' [N_paires], 'main_pair_idx', 'object_class'.
        Si l'image ne contient pas au moins une personne et un objet, 'hoi_logits' vaut None.
        """
        outputs = []
        for feats in self.extract_features(images):
            detection = feats['detections']
            hoi = self.predict_pairs(feats['h_feats'], feats['o_feats'],
                                     feats['h_boxes'], feats['o_boxes'], feats['o_labels'])
            if hoi is None:
                detection['hoi_logits'] = None
                detection['pair_boxes'] = None
            else:
                detection.update(hoi)
            outputs.append(detection)
        return outputs
