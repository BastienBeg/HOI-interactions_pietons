import torch
import torch.nn as nn

POSE_DIM = 17 * 5 + 1


def pose_features(kp, kp_found, h_boxes, o_boxes):
    """
    Features de pose de chaque paire k = (k // N_o, k % N_o), à partir des keypoints de la personne
    (kp [N_h, 17, 3] : x, y normalisés dans l'image, score) : coordonnées relatives à la boîte de la personne,
    coordonnées relatives à la boîte de l'objet (où sont les pieds, le bassin, les mains par rapport au vélo ?),
    confiance de chaque keypoint, et un indicateur « keypoints trouvés ». [N_paires, 86]
    """
    n_o = len(o_boxes)
    kp = kp.repeat_interleave(n_o, dim=0)                      # [P, 17, 3]
    found = kp_found.float().repeat_interleave(n_o).unsqueeze(1)
    h = h_boxes.repeat_interleave(n_o, dim=0).unsqueeze(1)    # [P, 1, 4]
    o = o_boxes.repeat(len(kp_found), 1).unsqueeze(1)

    def rel(b):
        wh = (b[..., 2:] - b[..., :2]).clamp(min=1e-3)
        return ((kp[..., :2] - b[..., :2]) / wh).clamp(-3, 3)

    conf = torch.sigmoid(kp[..., 2:])
    feats = torch.cat([rel(h) * conf, rel(o) * conf, conf], dim=2) * found.unsqueeze(2)
    return torch.cat([feats.flatten(1), found], dim=1)

class HOIHead(nn.Module):
    def __init__(self, geom_dim=14, hidden_dim=128, out_classes=3, dropout=0.0,
                 use_union=False, use_masks=False, use_pose=False):
        super().__init__()
        self.use_union, self.use_masks, self.use_pose = use_union, use_masks, use_pose

        # Réduction CNN pour les features humains
        self.human_cnn = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten() # [8 * 49 = 392]
        )

        # Réduction CNN pour les features objets
        self.object_cnn = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten() # [8 * 49 = 392]
        )

        # Branches optionnelles (expériences A3), absentes par défaut : sans elles, mêmes poids qu'avant
        in_dim = 392 + 392 + geom_dim
        if use_union:
            # features RoI de la boîte englobant la paire : le contexte entre la personne et l'objet
            self.union_cnn = nn.Sequential(
                nn.Conv2d(256, 128, kernel_size=3, padding=1), nn.ReLU(),
                nn.Conv2d(128, 32, kernel_size=3, padding=1), nn.ReLU(),
                nn.Conv2d(32, 8, kernel_size=3, padding=1), nn.ReLU(),
                nn.Flatten())  # [392]
            in_dim += 392
        if use_masks:
            # masques personne / objet dans la boîte d'union [2, 32, 32] : disposition spatiale fine
            self.mask_cnn = nn.Sequential(
                nn.Conv2d(2, 16, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool2d(2),   # 16x16
                nn.Conv2d(16, 32, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool2d(2),  # 8x8
                nn.Conv2d(32, 8, kernel_size=3, padding=1), nn.ReLU(),
                nn.Flatten())  # [8 * 64 = 512]
            in_dim += 512
        if use_pose:
            # 17 keypoints : position relative à la personne et à l'objet, confiance ; + indicateur de présence
            self.pose_mlp = nn.Sequential(nn.Linear(POSE_DIM, 64), nn.ReLU())
            in_dim += 64

        # Classifieur (dropout optionnel avant chaque couche dense)
        layers = [nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, out_classes)]
        if dropout > 0:
            layers = [nn.Dropout(dropout), layers[0], layers[1], nn.Dropout(dropout), layers[2]]
        self.classifier = nn.Sequential(*layers)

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
        # calcul 14 features geomètrique en fonction des boxes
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

        return torch.cat([wh, wo, ch, co, delta_c, dist_centers, wh_ratio, iou.unsqueeze(1)], dim=1) # [N_paires, 14]

    def forward(self, h_feats, o_feats, h_boxes, o_boxes, extra=None):
        """
        Inputs :
        - h_feats : [N_h, 256, 7, 7]
        - o_feats : [N_o, 256, 7, 7]
        - h_boxes : [N_h, 4] (x1, y1, x2, y2) normalisées
        - o_boxes : [N_o, 4]
        - extra : dict, seulement pour les branches optionnelles (cf. cache_extra.py) :
          'union_feats' [N_h * N_o, 256, 7, 7], 'pair_masks' [N_h * N_o, 2, 32, 32],
          'kp' [N_h, 17, 3], 'kp_found' [N_h]

        Output :
        - logits : [N_h * N_o, 3] scores HOI
        - pair_boxes : [N_h * N_o, 8] boxes des paires (hx1, hy1, hx2, hy2, ox1, oy1, ox2, oy2)
        """
        N_h, N_o = h_feats.shape[0], o_feats.shape[0]

        # Réduction CNN → [N_h, 392] et [N_o, 392]
        h_emb = self.human_cnn(h_feats)  # [N_h, 392]
        o_emb = self.object_cnn(o_feats)  # [N_o, 392]

        # Produit cartésien des embeddings : N_paires = N_h * N_o
        h_emb_exp = h_emb.unsqueeze(1).expand(-1, N_o, -1)  # [N_h, N_o, 392]
        o_emb_exp = o_emb.unsqueeze(0).expand(N_h, -1, -1)  # [N_h, N_o, 392]
        h_emb_flat = h_emb_exp.reshape(-1, 392)
        o_emb_flat = o_emb_exp.reshape(-1, 392)

        # Même produit cartésien pour les boxes
        h_boxes_exp = h_boxes.unsqueeze(1).expand(-1, N_o, -1)
        o_boxes_exp = o_boxes.unsqueeze(0).expand(N_h, -1, -1)

        # on reshape les boxes pour avoir [N_paires, 8]
        pair_boxes = torch.cat([
            h_boxes_exp.reshape(-1, 4),  # [N_paires, 4] pour humains
            o_boxes_exp.reshape(-1, 4)   # [N_paires, 4] pour objets
        ], dim=1)

        # Calcul des features géométriques pour chaque paire
        geom_feats = self.compute_pair_geometry(h_boxes, o_boxes)  # [N_h * N_o, geom_dim]

        # Concaténer tout : [N_paires, 392 + 392 + geom_dim] = [N_paires, 798]
        parts = [h_emb_flat, o_emb_flat, geom_feats]
        if self.use_union:
            parts.append(self.union_cnn(extra['union_feats']))
        if self.use_masks:
            parts.append(self.mask_cnn(extra['pair_masks']))
        if self.use_pose:
            parts.append(self.pose_mlp(pose_features(extra['kp'], extra['kp_found'], h_boxes, o_boxes)))
        pair_features = torch.cat(parts, dim=1)

        return self.classifier(pair_features), pair_boxes  # ([N_paires, 3], [N_paires, 8])


