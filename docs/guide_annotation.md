# Guide d'annotation (v2)

Ce guide fixe les règles d'annotation de la version 2 du dataset. Il remplace la définition de la v1
(*using* : les pieds sur les pédales / sur la planche ; *passif* : le reste), qui laissait beaucoup de cas
ambigus : cycliste arrêté les pieds au sol, skateur debout un pied sur la planche, pieds cachés ou flous.

Deux changements par rapport à la v1 :

1. **Nouvelle définition** : on distingue le fait d'être **sur** l'objet (en mouvement ou non) du fait d'être
   **à pied** avec l'objet. C'est aussi ce qui compte pour un véhicule autonome : une personne sur son vélo se
   comporte comme un cycliste, une personne qui pousse son vélo se comporte comme un piéton.
2. **Toutes les paires de l'image** sont annotées, et plus seulement une paire principale.

## Ce qu'on annote

Pour chaque image, on part des boîtes et des masques de COCO (personnes, vélos, skateboards). Pour chaque
objet, on indique quelle(s) personne(s) sont en relation avec lui, et laquelle.
Une paire (personne, objet) qui n'est pas annotée est considérée **sans relation** (*not concerned*).

### Labels fins

| Label fin | Vélo | Skateboard | Classe d'entraînement |
|---|---|---|---|
| `sur_mouvement` | roule, assis ou en danseuse | roule, pousse avec un pied, fait une figure avec la planche sous les pieds | *using* |
| `sur_arret` | sur le vélo à l'arrêt : assis, à califourchon, un ou deux pieds au sol | debout ou assis sur la planche immobile | *using* |
| `tient` | à pied, pousse, porte ou tient le vélo | porte ou tient la planche (main, bras, sous le bras, sur le dos) | *passif* |
| `proche` | à côté de son vélo sans le toucher | planche posée à ses pieds, sans pied dessus | *passif* |
| `incertain` | relation probable mais impossible à trancher | idem | exclu de l'entraînement, compté à part |

On annote un label fin, et le regroupement en 2 classes se fait au moment de l'entraînement. Si on change
d'avis sur la définition (par exemple, compter `sur_arret` comme *passif*), il suffit de changer le
regroupement, sans réannoter.

Le doute entre `sur_mouvement` et `sur_arret` n'a pas d'importance pour l'entraînement : les deux donnent
*using*. On choisit vite et on passe à la suite.

## Règles

**Être « sur » l'objet**

- Vélo : la personne est sur la selle, ou à califourchon sur le cadre (le vélo entre les jambes). Les pieds
  n'entrent pas en compte.
- Skateboard : au moins un pied est posé sur la planche et la personne est en position de rouler (y compris en
  poussant avec l'autre pied). Pendant une figure, la planche sous les pieds ou juste en dessous compte comme
  `sur_mouvement`.
- Personne assise **à côté** de sa planche (banc, marche, trottoir), les pieds posés dessus : elle doit se lever
  pour rouler, elle se comporte comme un piéton : `proche`. Assise **sur** la planche : `sur_arret`.
- Passager d'un vélo (porte-bagage, siège enfant) : `sur_mouvement` ou `sur_arret`, comme le conducteur.

**Être « à pied » avec l'objet**

- Une personne qui marche à côté de son vélo, la main sur le guidon : `tient`.
- Une personne qui enjambe ou monte sur son vélo : `sur_arret` si une jambe est déjà de l'autre côté du cadre,
  sinon `tient`.
- `proche` seulement si l'objet est visiblement **le sien** ou l'accompagne : vélo garé contre lequel elle attend,
  planche posée à ses pieds. Une personne qui passe à côté d'un vélo garé n'a **pas de relation** avec lui.

**Visibilité**

- Une personne partiellement visible (par exemple seulement les jambes) s'annote si la relation est lisible.
- Si on ne voit pas assez la personne ou l'objet pour juger, on met `incertain` plutôt que de deviner.
- Les annotations COCO de foule (`iscrowd`) et les objets minuscules sans relation lisible sont ignorés.
- **Seuils de taille** : les paires dont la personne fait moins de 50 px de haut, ou l'objet moins de 20 px
  (racine de l'aire de sa boîte), sont ignorées à l'entraînement et à l'évaluation (`train_v2.py`). Sur la
  première annotation, 52 % des relations avec une personne de moins de 50 px étaient `incertain`, et le modèle
  n'en classait correctement que 32 %. Inutile de passer du temps à les annoter.

**Plusieurs paires**

- Un objet est en général en relation avec une seule personne. Un vélo peut en avoir deux (conducteur et
  passager), et une personne peut tenir deux objets.
- On ne cherche pas à relier tout le monde : seulement les relations réelles. Le reste est *not concerned*.

## Cas tirés de l'audit de la v1

Images relevées par l'audit (`mask-r-cnn/results/audit/audit_labels.csv`). Label v1 entre parenthèses ;
le label v2 est une proposition, **à confirmer par Bastien** en revoyant l'image.

| Image | Ce qu'on voit | Label v2 proposé |
|---|---|---|
| 000000310278 (using) | cycliste à l'arrêt sur son vélo, téléphone à l'oreille | `sur_arret` |
| 000000261888 (using) | cycliste à côté ou à califourchon sur son vélo, à l'arrêt | `sur_arret` ou `tient` selon la position de la jambe |
| 000000114183 (passif) | personne sur le vélo, qui semble rouler | `sur_mouvement` |
| 000000231334 (passif) | skateur debout, un pied sur la planche | `sur_arret` |
| 000000155498 (using) | planche relevée à côté des pieds | `proche` ou `tient` |
| 000000534297 (passif) | personne qui tient sa planche | `tient` |
| 000000333532 (passif) | planche éjectée loin des pieds pendant une figure | `incertain` |

## Organisation

- Les images de la v1 sont relues en commençant par les plus suspectes de l'audit, triées par la colonne `suspicion`.
- **Mesure de cohérence** : une centaine d'images, tirées au hasard, sont réannotées quelques jours plus tard sans
  regarder la première annotation. Le taux d'accord donne le plafond réaliste du modèle.
- L'annotation v2 est enregistrée dans un fichier séparé : `data/dataset.json` (v1) reste intact, pour que les
  résultats de la v1 restent reproductibles.

## Outil

Depuis la racine du repo, avec l'image Docker du README (`docker build -t hoi-pietons .`). Chaque commande
démarre un conteneur qui lance le script, et le conteneur s'arrête et se supprime à la fin (Ctrl+C pour l'outil).

```bash
# Une seule fois : annotations d'instances COCO et images manquantes (~240 Mo + ~1900 images, non versionnés)
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD":/workspace hoi-pietons \
    python dataset_generation/prepare_v2.py

# Annotation : lancer, puis ouvrir http://localhost:7860 (Ctrl+C pour arrêter, on reprend où on s'était arrêté)
docker run --rm -it --user "$(id -u):$(id -g)" -e HOME=/tmp -p 7860:7860 -v "$PWD":/workspace hoi-pietons \
    python dataset_generation/annotation_app.py
```

Options à ajouter à la fin de la commande d'annotation :

- `--source skipfile` : images écartées en v1 (`--source tout` : v1 puis skipfile) ;
- `--controle 100` : réannotation à l'aveugle de 100 images déjà annotées, pour la mesure de cohérence
  (résultat dans `data/annotations_v2_controle.json`).

Sans Docker, avec les dépendances de `requirements.txt` installées : `python dataset_generation/annotation_app.py`.

L'outil affiche toutes les instances COCO numérotées (P1, P2… pour les personnes, V1… pour les vélos, S1… pour
les skateboards) et une vignette par paire plausible (boîtes qui se touchent ou proches). Une paire absente de la
liste s'ajoute avec les menus « Personne » / « Objet ». Chaque image est enregistrée en passant à la suivante,
avec le temps passé dessus, dans `data/annotations_v2.json` ; on peut s'arrêter et reprendre à tout moment.
« Précédente » ne sauvegarde pas l'image en cours.
