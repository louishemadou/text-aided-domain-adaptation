# Text-Aided Domain Adaptation

Implémentation de l’article “[Adapting Without Seeing: Text-Aided Domain Adaptation for Adapting CLIP-like Models to Novel Domains](https://hal.science/hal-04889885v1)”.
L’objectif est d’entraîner un classifieur sur un ou plusieurs domaines sources afin qu’il se généralise à des domaines cibles jamais rencontrés lors de l’apprentissage.

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Organisation des données

Chaque dataset correspond à une tâche de classification qui comporte plusieurs domaines.
La structure de répertoires attendue est :

```text
img_root
└── Dataset
    ├── Domaine_1
    │   ├── Classe_A
    │   │   ├── image_001.jpg
    │   │   └── image_002.jpg
    │   └── Classe_B
    │       └── image_003.jpg
    └── Domaine_2
        └── Classe_A
            └── image_004.jpg
```

**Arguments principaux :**
- `img_root` : chemin vers le dossier racine des datasets
- `dataset` : nom du dataset à utiliser
- `tgt_domains` : liste des domaines cibles
- `src_domains` : liste des domaines sources

### Enregistrer un dataset

- Ajoutez la description textuelle de chaque domaine dans la variable `DATASET_DOMAIN_TO_DESCR` du fichier `utils.py`.
  _Si une description n’est pas disponible, indiquer simplement "image"._
- Renseignez aussi le nombre de classes dans la variable `DATASET_TO_NUM_CLASSES`.

---

## Utilisation des modèles CLIP

Cette méthode s’appuie sur des modèles CLIP pré-entraînés disponibles publiquement.

**Arguments importants :**
- `clip_model` : nom du modèle CLIP
- `pretrained` : source des données de pré-entraînement

Une liste des différents modèles et pré entrainements disponibles ainsi que leurs performances sur 38 jeux de classification est disponible à ce [lien](https://github.com/mlfoundations/open_clip/blob/main/docs/openclip_results.csv).

**NB :** Indiquez la dimension de l’espace latent utilisée par le modèle dans `CLIP_MODEL_TO_SPACE_DIM` du fichier `utils.py`.
Le script `load_clip_model.py` permet de valider le chargement du modèle et indique la taille de l’espace latent.

**Sans accès Internet :**
Vous rencontrerez une erreur de ce type si Internet n'est pas disponible sur la machine ou le serveur sur lequel ce code est exectué :

```FileNotFoundError: Failed to download file (open_clip_pytorch_model.bin) for timm/vit_base_patch16_clip_224.openai. Last error: An error happened while trying to locate the file on the Hub and we cannot find the requested files in the local cache. Please check your connection and try again or make sure your Internet connection is on. ```

Dans ce cas, le script essaye de télécharger le modèle à ce [lien](https://huggingface.co/timm/vit_base_patch16_clip_224.openai), dont l'URL est directement lié au nom du modèle mentionné dans l'erreur (`timm/vit_base_patch16_clip_224.openai`) mais n'y parvient pas, faute de connexion. Pour contourner le problème, téléchargez les poids sur un autre poste, puis placez-les manuellement dans le dossier :

```text
$HF_HOME/hub/models--timm--vit_base_patch16_clip_224.openai/
```

---

## Augmentation basée sur le texte

### Mode 1 : descriptions textuelles connues

Ce mode est adapté aux cas où on peut décrire avec du texte les domaines source et cible (*painting, photo, synthetic image*...).

Ajoutez la balise `--adapt` à la commande.

L’option `--force_retrain` force le ré-entraînement des fonctions d’adaptation.

### Mode 2 (TADA*) : pas de description textuelle disponible

Ce mode est adapté aux cas où on n'a aucune description textuelle des domaines source et/ou cible. Les images sont ainsi augmentées avec les styles présents dans ```captions/styles.txt```.

Ajouter les balises ```--adapt --tada_star``` à l'exécution du code.

---

## Méthodes de fine tuning CLIP prises en charge

- **LP (Linear Probing)** : fine-tuning de la tête de classification
- **LP+WiSE** : fine-tuning robuste de la tête de classification ([WiSE](https://arxiv.org/abs/2109.01903))
- **CoOp** : méthode de *prompt learning* ([CoOp](https://arxiv.org/abs/2109.01134))
- **CoCoOp** : méthode de *prompt learning* plus robuste à un changement de domaine. ([CoCoOp](https://arxiv.org/abs/2203.05557))

---

## Fonctionnement du code

Le code effectue ces étapes:

1. Chargement du modèle CLIP
2. Pré-calcul des représentations CLIP (images et captions)
3. (Facultatif) Calcul des fonctions d'augmentation et adaptation des représentations CLIP des images source
4. Entraînement du modèle basé CLIP

---

## Exemples de commande

Fine tuning de CLIP avec la méthode linear probing sur le domaine **real** de domain_net, test sur **infograph**.
```bash
python main.py --dataset domain_net --tgt_domains infograph --src_domains real --FT_method LP --output_dir LP
```

Fine tuning de CLIP avec la méthode CoOp sur le domaine **real** de domain_net, test sur **infograph**, adaptation avec TADA
```bash
python main.py --dataset domain_net --tgt_domains infograph --src_domains real --FT_method CoOp --adapt --output_dir CoOp
```

Fine tuning de CLIP avec la méthode LP+WiSE sur le domaine **real** de domain_net, test sur **infograph, sketch, painting, clipart, quickdraw**, adaptation avec TADA*
```bash
python main.py --dataset domain_net --tgt_domains infograph sketch painting clipart quickdraw --src_domains real --FT_method LP --wise --adapt --tada_star
```

---

## Recherche d’une description textuelle optimale

Le script `mean_similarity.py` calcule la similarité cosinus moyenne, dans l’espace CLIP, entre les images d’un domaine et une liste de descriptions textuelles.

**Arguments :**
- `domains` : N domaines
- `descrs` : M descriptions

**Sortie :**
Tableau N x M de scores de similarité cosinus moyenne.

---

## Inférence

Afin d'accélérer les calculs, les images sont pré-encodées et leurs représentations sont utilisées en entrée des modèles qu'on entraîné (LP, CoOp, etc). La classe `FullModel` de `models/full_model.py` permet d'effectuer à la fois l'encodage et la prédiction de classe finale.

`inference.ipynb` donne la marche à suivre pour utiliser le modèle ainsi entraîné sur des images arbitraires.

---