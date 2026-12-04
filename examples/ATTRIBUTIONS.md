# Images d'exemple

Images issues de MS-COCO 2017, exclues de l'entraînement du modèle final (liste dans
`mask-r-cnn/configs/demo_images.json`), sélectionnées parmi celles publiées sous une licence Creative Commons
autorisant la réutilisation et la modification. Les six premières ont été choisies à la main pour illustrer les
cas ; les trois `multi_*` ont été choisies sur un critère d'annotation (scène avec plusieurs relations, using et
passif) avant toute prédiction du modèle. Les annotations COCO sont sous licence CC BY 4.0 ; chaque image garde la licence
de sa source Flickr indiquée ci-dessous. Les images de `docs/images/` en sont des versions annotées par le modèle.

| Fichier | Cas | Image COCO | Licence | Source Flickr |
|---|---|---|---|---|
| `velo_using.jpg` | vélo, using | [000000294379](http://images.cocodataset.org/train2017/000000294379.jpg) | [Attribution License](http://creativecommons.org/licenses/by/2.0/) | [lien](http://farm4.staticflickr.com/3151/2826493074_e5392d8b1e_z.jpg) |
| `velo_passif.jpg` | vélo, passif | [000000174304](http://images.cocodataset.org/train2017/000000174304.jpg) | [Attribution License](http://creativecommons.org/licenses/by/2.0/) | [lien](http://farm5.staticflickr.com/4033/4367364835_cfa9a75557_z.jpg) |
| `skate_using.jpg` | skateboard, using | [000000458955](http://images.cocodataset.org/train2017/000000458955.jpg) | [Attribution License](http://creativecommons.org/licenses/by/2.0/) | [lien](http://farm3.staticflickr.com/2443/3808328616_b12071c3d6_z.jpg) |
| `skate_passif.jpg` | skateboard, passif | [000000268617](http://images.cocodataset.org/train2017/000000268617.jpg) | [Attribution-ShareAlike License](http://creativecommons.org/licenses/by-sa/2.0/) | [lien](http://farm4.staticflickr.com/3618/3413621840_52a9a773d0_z.jpg) |
| `limite_choix_paire.jpg` | deux personnes, deux vélos | [000000034815](http://images.cocodataset.org/train2017/000000034815.jpg) | [Attribution-ShareAlike License](http://creativecommons.org/licenses/by-sa/2.0/) | [lien](http://farm4.staticflickr.com/3610/3565815506_600238a450_z.jpg) |
| `limite_vue_dessus.jpg` | skateboard vu du dessus | [000000337488](http://images.cocodataset.org/train2017/000000337488.jpg) | [Attribution License](http://creativecommons.org/licenses/by/2.0/) | [lien](http://farm4.staticflickr.com/3279/2965166985_991be5aec9_z.jpg) |
| `multi_216930.jpg` | scène à plusieurs relations (skateboards) | [000000216930](http://images.cocodataset.org/train2017/000000216930.jpg) | [Attribution-ShareAlike License](http://creativecommons.org/licenses/by-sa/2.0/) | [lien](http://farm5.staticflickr.com/4073/4886337019_438df8bdd3_z.jpg) |
| `multi_351439.jpg` | scène à plusieurs relations (skateboards et vélo) | [000000351439](http://images.cocodataset.org/train2017/000000351439.jpg) | [Attribution License](http://creativecommons.org/licenses/by/2.0/) | [lien](http://farm8.staticflickr.com/7089/7180975941_fb20f99154_z.jpg) |
| `multi_129648.jpg` | scène à plusieurs relations (skateboards) | [000000129648](http://images.cocodataset.org/train2017/000000129648.jpg) | [Attribution License](http://creativecommons.org/licenses/by/2.0/) | [lien](http://farm5.staticflickr.com/4141/5438252538_cd61f3cf7f_z.jpg) |

La bannière du README (`docs/images/banner.png`, générée par `docs/make_banner.py`) reprend trois des images ci-dessus :
`velo_using`, `skate_using` et `multi_351439`, avec leurs licences respectives.
