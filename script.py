import fiftyone as fo
import fiftyone.zoo as foz
import utils
# Télécharger COCO dataset
dataset = foz.load_zoo_dataset(
    "coco-2017",
    split="validation",
    label_types=["segmentations"],  # <= obligatoire
    classes=["person", "skateboard"],
    max_samples=400,  # pour tester
    shuffle=True
)


# Exemple d'utilisation
json_path = "data/dataset.json"
donnees = utils.traiter_et_sauvegarder_dataset(json_path, len(dataset), "skateboard", dataset)

# Pour reprendre un traitement interrompu plus tard
# donnees = utils.traiter_et_sauvegarder_dataset(json_path, 10, "skateboard")  # Traitera 5 images supplémentaires

# Pour charger les données sans traitement
# donnees = utils.charger_donnees_json(json_path)
# print(donnees)  # Affiche les données chargées

# data_annoté = annoter_sample(data)
# print(data_annoté["label"])  # Affiche l'annotation choisie