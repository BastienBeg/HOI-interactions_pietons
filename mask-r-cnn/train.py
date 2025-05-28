import torch
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader
import mask_rcnn as mk
from torchvision.ops import box_iou
import custom_dl as dl

json_file = "data/dataset.json"  
root_dir = "data"  # Répertoire racine des images

dataloader, dataset = dl.create_hoi_dataloader(
    json_file=json_file,
    root_dir=root_dir,
    batch_size=1,
    shuffle=True
)

# Vérifier si CUDA est disponible
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"CUDA est disponible. Utilisation du GPU : {torch.cuda.get_device_name(0)}")
    # Peut être utile pour optimiser si la taille des entrées ne varie pas beaucoup
    # torch.backends.cudnn.benchmark = True
else:
    device = torch.device("cpu")
    print("CUDA n'est pas disponible. Utilisation du CPU.")

model = mk.MaskRCNNWithHOI()
model.to(device)

model.maskrcnn.eval()
model.hoi_head.train()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion_hoi = CrossEntropyLoss()

for images, targets in dataloader:  # images: list[Tensor], targets: list[dict]
    images = list(image.to(device) for image in images)
    targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
    print(targets)

    outputs = model(images)

    # On concatène les prédictions et les cibles HOI
    hoi_logits_all = []
    hoi_labels_all = []

    for i in range(len(images)):
        hoi_logit = outputs[i]["hoi_logits"]  # [N_paires_i, 3]
        hoi_labels = dl.create_target(outputs[i], targets[i])

        if hoi_logit.numel() > 0:
            hoi_logits_all.append(hoi_logit)
            hoi_labels_all.append(hoi_labels)
    print("Logit,collecté : ", hoi_logits_all)
    print("Labels,collecté : ", hoi_labels_all)

    if len(hoi_logits_all) == 0:
        continue  # Pas de paires détectées dans ce batch

    # On concatène pour avoir tous les logits et les labels
    logits = torch.cat(hoi_logits_all, dim=0)   # [total_N_paires, 3]
    labels = torch.cat(hoi_labels_all, dim=0)   # [total_N_paires]

    loss_hoi = criterion_hoi(logits, labels)
    # Backprop
    optimizer.zero_grad()
    loss_hoi.backward()
    optimizer.step()
    print(f"Loss HOI: {loss_hoi.item():.4f}")
    break # On test




