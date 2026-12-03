import torch
import torch.nn as nn

class HOIHead(nn.Module):
    def __init__(self, geom_dim=14, hidden_dim=128, out_classes=3, dropout=0.0):
        super().__init__()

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

        # Classifieur (dropout optionnel avant chaque couche dense)
        layers = [nn.Linear(392 + 392 + geom_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, out_classes)]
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

    def forward(self, h_feats, o_feats, h_boxes, o_boxes):
        """
        Inputs :
        - h_feats : [N_h, 256, 7, 7]
        - o_feats : [N_o, 256, 7, 7]
        - h_boxes : [N_h, 4] (x1, y1, x2, y2) normalisées
        - o_boxes : [N_o, 4]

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
        pair_features = torch.cat([h_emb_flat, o_emb_flat, geom_feats], dim=1)

        return self.classifier(pair_features), pair_boxes  # ([N_paires, 3], [N_paires, 8])


