import fiftyone.zoo as foz
import os
import utils
# Télécharger COCO dataset
classe = "bicycle"
split = "train"
dataset = foz.load_zoo_dataset(
    "coco-2017",
    split=split,
    label_types=["segmentations"],  # <= obligatoire
    classes=["person", classe],
    max_samples=3000,  # pour tester
    shuffle=True
)

# Exemple d'utilisation
json_path = os.path.join(utils.REPO_ROOT, "data", "dataset.json")
donnees = utils.annotate_save_dataset(json_path, len(dataset), classe, dataset)

# Pour reprendre un traitement interrompu plus tard
# donnees = utils.traiter_et_sauvegarder_dataset(json_path, 10, "skateboard")  # Traitera 5 images supplémentaires

# Pour charger les données sans traitement
# donnees = utils.load_unzip_dataset(json_path)
# print(donnees)  # Affiche les données chargées

# data_annoté = annoter_sample(data)
# print(data_annoté["label"])  # Affiche l'annotation choisie