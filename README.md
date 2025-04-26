# TX HOI Dataset et Finetuning

## A faire

- [x] Corriger le scirpt pour qu'il charge les images dans un dossier avec un nom qui se trouve dans la structure de donnée associé
- [x] Corriger le scirpt pour qu'il charge bien les données dans le Json
- [x] Fix le décodage des masques 
- [x] Faire des fonctions pour load le dataset avec les fichiers qu'on a créé
- [ ] Annoter les 600 images

- [ ] Analyser le modèle qu'on a pour le rapport

## Explication

Actuellement le script permet de charger un dataset de fiftyone et d'afficher les masques corectement sur les images, on peut cliquer sur l'image que l'on souhaite garder, puis il doit mettre la structure json dans un fichier json avec toutes les informations de la forme suivante : 

{
    id_image: 123456,
    nom_image: "image.jpg",
    chemin_image: "raw_images/image.jpg",
    url_coco : "http://images.cocodataset.org/val2017/000000123456.jpg",
    type_image: "bicycle/skateboard",
    masques: {
        "person": [
            {"mask" : mask 1, "bbox" : [x1, y1, w1, h1] }, 
            {"mask" : mask 2, "bbox" : [x2, y2, w2, h2] },...
        ],
        "agent": [
            {"mask" : mask 1, "bbox" : [x1, y1, w1, h1] }, 
            {"mask" : mask 2, "bbox" : [x2, y2, w2, h2] },...
        ]
    }
    label: "using/passif"
}