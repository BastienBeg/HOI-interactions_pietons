import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection.mask_rcnn import MaskRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.ops import box_iou
import torch.nn.functional as F


# --- HOI HEAD DEFINITION ---
class HOIHead(nn.Module):
    def __init__(self, geom_feat_dim=15):
        super().__init__()

        self.human_feat = nn.Sequential(
            nn.Conv2d(256, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.object_feat = nn.Sequential(
            nn.Conv2d(256, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Linear(32 * 2 + geom_feat_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 3)  # classes: using, passif, non_concerned
        )

    def forward(self, h_feats, o_feats, geom_feats):
        N_h, C, H, W = h_feats.shape
        N_o = o_feats.shape[0]

        h_red = self.human_feat(h_feats).view(N_h, -1)  # [N_h, 32]
        o_red = self.object_feat(o_feats).view(N_o, -1)  # [N_o, 32]

        all_logits = []
        for i in range(N_h):
            for j in range(N_o):
                geom = geom_feats[i * N_o + j]  # [geom_dim]
                concat = torch.cat([h_red[i], o_red[j], geom], dim=0)
                logits = self.classifier(concat)
                all_logits.append(logits)

        return torch.stack(all_logits)  # [N_pairs, 3]


# --- BUILD CUSTOM MASK R-CNN ---
class MaskRCNNWithHOI(nn.Module):
    def __init__(self, num_classes=91, geom_feat_dim=15):
        super().__init__()
        backbone = resnet_fpn_backbone('resnet50', pretrained=True)
        anchor_generator = AnchorGenerator(
            sizes=((32, 64, 128, 256, 512),),
            aspect_ratios=((0.5, 1.0, 2.0),)
        )

        self.maskrcnn = MaskRCNN(backbone, num_classes=num_classes, rpn_anchor_generator=anchor_generator)
        for param in self.maskrcnn.parameters():
            param.requires_grad = False

        self.hoi_head = HOIHead(geom_feat_dim)

    def forward(self, images, targets=None):
        images, targets = self.maskrcnn.transform(images, targets)

        # Backbone + RPN
        features = self.maskrcnn.backbone(images.tensors)
        proposals, _ = self.maskrcnn.rpn(images, features, targets)

        # ROI features
        box_features = self.maskrcnn.roi_heads.box_roi_pool(features, proposals, images.image_sizes)

        # Class logits and bbox regression
        box_features_flatten = self.maskrcnn.roi_heads.box_head(box_features)
        class_logits, box_regression = self.maskrcnn.roi_heads.box_predictor(box_features_flatten)

        # Postprocess detections
        detections, _ = self.maskrcnn.roi_heads.postprocess_detections(
            class_logits, box_regression, proposals, images.image_sizes
        )

        detections = self.maskrcnn.transform.postprocess(detections, images.image_sizes, images.image_sizes)

        # Build person/object features
        person_feats, object_feats = [], []
        person_boxes, object_boxes = [], []

        for det, proposal in zip(detections, proposals):
            labels = det['labels']
            boxes = det['boxes']
            for i, lbl in enumerate(labels):
                if lbl == 1:
                    person_feats.append(box_features[i])
                    person_boxes.append(boxes[i])
                elif lbl in [2, 4]:
                    object_feats.append(box_features[i])
                    object_boxes.append(boxes[i])

        if len(person_feats) == 0 or len(object_feats) == 0:
            return {'hoi_logits': torch.empty(0, 3)}

        h_feats = torch.stack(person_feats)
        o_feats = torch.stack(object_feats)
        geom_feats = compute_geom_feats(person_boxes, object_boxes)
        logits = self.hoi_head(h_feats, o_feats, geom_feats)

        return {
            'hoi_logits': logits,
            'person_boxes': person_boxes,
            'object_boxes': object_boxes
        }


# --- HELPER FOR GEOMETRIC FEATURES ---
def compute_geom_feats(h_boxes, o_boxes):
    feats = []
    for h in h_boxes:
        for o in o_boxes:
            cx_h, cy_h = (h[0]+h[2])/2, (h[1]+h[3])/2
            cx_o, cy_o = (o[0]+o[2])/2, (o[1]+o[3])/2
            dx, dy = cx_o - cx_h, cy_o - cy_h
            w_h, h_h = h[2]-h[0], h[3]-h[1]
            w_o, h_o = o[2]-o[0], o[3]-o[1]

            geom = torch.tensor([
                cx_h, cy_h, w_h, h_h,
                cx_o, cy_o, w_o, h_o,
                dx, dy,
                dx / (w_h + 1e-5), dy / (h_h + 1e-5),
                (w_o * h_o) / (w_h * h_h + 1e-5)
            ])
            feats.append(geom)
    return torch.stack(feats)


# --- TRAINING LOOP ---
def train(model, dataloader, optimizer, criterion):
    model.train()
    for param in model.maskrcnn.parameters():
        param.requires_grad = False
    for param in model.hoi_head.parameters():
        param.requires_grad = True

    for images, annotations in dataloader:
        outputs = model(images)
        hoi_logits = outputs['hoi_logits']

        if hoi_logits.numel() == 0:
            continue

        h_boxes = outputs['person_boxes']
        o_boxes = outputs['object_boxes']
        gt_h_box = annotations['gt_person_box']
        gt_o_box = annotations['gt_object_box']
        gt_label = annotations['label']

        targets = torch.full((len(h_boxes) * len(o_boxes),), 2, dtype=torch.long)
        best_idx = find_matching_pair(h_boxes, o_boxes, gt_h_box, gt_o_box)
        if gt_label == 'using':
            targets[best_idx] = 0
        elif gt_label == 'passif':
            targets[best_idx] = 1

        loss = criterion(hoi_logits, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def find_matching_pair(h_boxes, o_boxes, gt_h, gt_o):
    ious_h = box_iou(torch.stack(h_boxes), gt_h.unsqueeze(0)).squeeze(1)
    ious_o = box_iou(torch.stack(o_boxes), gt_o.unsqueeze(0)).squeeze(1)
    score = torch.ger(ious_h, ious_o)
    return score.argmax().item()
