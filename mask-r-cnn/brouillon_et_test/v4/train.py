import torch
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader
import mask_rcnn as mk

dataloader = DataLoader()
model = mk.MaskRCNNWithHOI()
device = "cpu"

model.train()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion_hoi = CrossEntropyLoss()

for images, targets in dataloader:  # images: list[Tensor], targets: list[dict]
    images = list(image.to(device) for image in images)
    targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

    # Forward pass
    outputs = model(images, targets)  # output is a list[dict] with 'hoi_logits' inside

    # On concatène les prédictions et les cibles HOI
    hoi_logits_all = []
    hoi_labels_all = []

    for i in range(len(images)):
        output_i = outputs[i]["hoi_logits"]       # [N_paires_i, 3]
        labels_i = targets[i]["hoi_labels"]       # [N_paires_i]

        if output_i.numel() > 0:  # skip si 0 paire détectée
            hoi_logits_all.append(output_i)
            hoi_labels_all.append(labels_i)

    # Skip si aucun logit dans le batch
    if not hoi_logits_all:
        continue

    logits = torch.cat(hoi_logits_all, dim=0)   # [total_N_paires, 3]
    labels = torch.cat(hoi_labels_all, dim=0)   # [total_N_paires]

    loss_hoi = criterion_hoi(logits, labels)

    # Perte totale : on peut combiner avec la perte normale de Mask R-CNN
    # Ex. model retourne aussi 'loss_classifier', 'loss_mask', etc.
    loss_total = loss_hoi
    if isinstance(outputs, dict) and "loss_classifier" in outputs:
        loss_total += sum(v for k, v in outputs.items() if k.startswith("loss_"))

    # Backprop
    optimizer.zero_grad()
    loss_total.backward()
    optimizer.step()

    print(f"Loss HOI: {loss_hoi.item():.4f} | Loss total: {loss_total.item():.4f}")
