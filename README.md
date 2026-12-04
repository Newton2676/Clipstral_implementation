# Clipstral_implementation

# Recherche d'images par texte avec Clipstral

Recherche sémantique dans un dataset d'images à partir d'une description en texte libre, en français comme en anglais, à l'aide de **Mistral Multimodal Embed** (alias **Clipstral**), sans entraînement ni annotation (zero-shot).

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![License](https://img.shields.io/badge/Code-Apache%202.0-green) ![Model](https://img.shields.io/badge/Model-Clipstral%201.24B-orange)

## Principe

Clipstral est un encodeur multimodal open source (Apache 2.0, 1,24B de paramètres) qui projette **images, vidéos et texte multilingue dans un même espace vectoriel de 1024 dimensions**. Deux contenus sémantiquement proches ont des vecteurs proches.

Le projet exploite cette propriété en trois étapes :

1. **Indexation** : chaque image du dataset est encodée une seule fois en un vecteur, mis en cache sur disque.
2. **Requête** : la description textuelle (« un camion de pompier rouge », « a golf ball on the grass ») est encodée dans le même espace.
3. **Recherche** : les images sont classées par similarité cosinus avec la requête (simple produit scalaire, les vecteurs étant normalisés).

Aucun entraînement n'est effectué : le modèle est utilisé tel quel, en inférence uniquement. Ajouter des images au dataset revient simplement à encoder les nouvelles.

## Dataset

Le script télécharge automatiquement **Imagenette** (fastai, licence Apache 2.0) : un sous-ensemble d'ImageNet de ~13 000 images réparties en 10 classes (tench, English springer, cassette player, chain saw, church, French horn, garbage truck, gas pump, golf ball, parachute).

> Remarque : la bibliothèque `datasets` de Hugging Face (>= 4.0) ne charge plus les datasets à script ; le téléchargement se fait donc directement depuis la source officielle fastai.

## Installation

```bash
git clone https://github.com/Newton2676/clipstral-image-search.git
cd clipstral-image-search
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install torch transformers datasets pillow numpy matplotlib accelerate
```

Le modèle (~2,5 Go) est téléchargé depuis [Hugging Face](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) au premier lancement.

### Stockage du cache (Windows)

Par défaut, le cache Hugging Face va sur `C:\Users\<user>\.cache\huggingface`. Pour le placer sur un autre disque, au tout début du script :

```python
os.environ["HF_HOME"] = r"D:\hf_cache"
```

## Utilisation

Tout se fait dans le notebook `Clipstral_implementation.ipynb` :

1. Ouvrir le notebook dans Google Colab : `Fichier` > `Importer le notebook`, ou depuis GitHub avec le bouton « Open in Colab ».
2. Activer le GPU : `Exécution` > `Modifier le type d'exécution` > **T4 GPU** (avant le premier lancement).
3. Exécuter les cellules dans l'ordre : téléchargement du modèle et d'Imagenette, indexation, puis requêtes.

Les requêtes se définissent directement dans la cellule de recherche :

```python
for query in ["a red fire truck", "un instrument de musique ancien",
              "une église en pierre", "a dog running in grass"]:
    run_query(query, top_k=10)
```

Paramètres dans les premières cellules :

| Variable | Rôle | Recommandation |
| --- | --- | --- |
| `IMAGENETTE_URL` | 160px (`imagenette2-160.tgz`) ou pleine résolution (`imagenette2.tgz`) | pleine résolution pour de meilleurs résultats |
| `N_IMAGES` | nombre d'images indexées | 100 (CPU de test) à 5000+ (GPU) |
| `BATCH_SIZE` | images par lot pendant l'encodage | 8 (CPU) à 32 (GPU) |

Sur GPU, le device (`cuda`/`cpu`) et la précision (`bfloat16`/`float32`) sont détectés automatiquement.

## Google Colab

Le notebook est pensé pour être exécuté dans Colab avec un GPU (T4) :

1. `Exécution` > `Modifier le type d'exécution` > **T4 GPU** (à activer **avant** le premier lancement, sinon la session redémarre).
2. Si le notebook reprend un `argparse`, utiliser `parser.parse_known_args()` (les arguments de ligne de commande de Jupyter ne sont pas reconnus) et préférer une liste de requêtes en dur au mode interactif `input()`.
3. Supprimer la variable `HF_HOME` (chemin Windows sans objet sur Colab).

Avec un GPU, l'encodage de 5000 images prend quelques minutes.

## Points importants de l'implémentation

- **Échantillonnage aléatoire du dataset** : les images sont mélangées (graine fixe) avant de prendre les `N_IMAGES` premières. Sans cela, `os.walk` parcourt les dossiers par classe et les 500 premières images appartiennent presque toutes à la même classe, ce qui ruine la recherche.
- **Cache des embeddings** : les vecteurs sont sauvegardés (`image_embeddings.npy`) ; un relancement ne ré-encode rien tant que le dataset est inchangé.
- **Similarité** : les vecteurs sont L2-normalisés, donc le produit scalaire est directement la similarité cosinus (scores entre -1 et 1).

## Résultats attendus

Sur Imagenette pleine résolution, la recherche retourne en priorité les images de la classe correspondante à la requête. En classification zero-shot (encodage des 10 noms de classes), Clipstral atteint ~79% de précision top-1 selon [l'annonce de Mistral](https://mistral.ai/news/mistral-multimodal-embed/). Les requêtes descriptives de type légende photo (« a small dog running through tall grass ») donnent de meilleurs résultats que les requêtes d'un mot.

## Limites de l'implémentation

Les performances obtenues ici restent en deçà du potentiel de Clipstral. Ce projet ayant été mené avec des ressources de calcul limitées, plusieurs compromis dégradent les résultats :

- **Nombre d'images indexées** : faute de GPU performant, seul un échantillon réduit du dataset a été indexé (`N_IMAGES` baissé). Les images pertinentes à une requête peuvent donc simplement ne pas être dans l'index.
- **Résolution des images** : la version 160px d'Imagenette a parfois été utilisée pour gagner du temps ; les embeddings sont moins riches qu'en pleine résolution.
- **Pas de prétraitement avancé** : les images sont redimensionnées sans recadrage intelligent ni augmentation, ce qui dégrade la qualité des vecteurs sur les compositions atypiques.
- **Requêtes courtes** : Clipstral est optimisé pour des descriptions de type légende photo ; les requêtes d'un ou deux mots utilisées dans certains tests exploitent mal cet avantage.
- **Similarité brute** : un simple produit scalaire sur l'ensemble de l'index suffit à petite échelle, mais ni re-ranking ni filtrage par seuil ne sont appliqués.

### Pistes d'amélioration

- Mélanger l'échantillon avec `shuffle(seed=0)` avant le `select` pour garantir un index multi-classes.
- Indexer l'intégralité d'Imagenette en pleine résolution (GPU recommandé).
- Normaliser explicitement les vecteurs (`x / ||x||`) avant le produit scalaire plutôt que de supposer la normalisation par le modèle.
- Enrichir les requêtes textuelles (descriptions détaillées plutôt que mots-clés).
- Ajouter un re-ranking ou un score de seuil pour filtrer les faux positifs.

## Structure du projet

```text
.
├── Clipstral_implementation.ipynb   # notebook principal (indexation + recherche)
└── README.md
```

## Remerciements

Ce projet a été réalisé avec l'aide de **Vibe** (agent IA de Mistral AI), qui a assisté dans la rédaction du code et de ce README.

L'ensemble des expérimentations (téléchargement du modèle, indexation du dataset, requêtes de recherche) a été exécuté sur **Google Colab** avec un runtime **GPU T4**, l'infrastructure locale ne disposant pas de GPU suffisant.

## Dépannage

| Symptôme | Cause | Solution |
| --- | --- | --- |
| `os error 112` pendant le téléchargement | disque plein | libérer de l'espace ou définir `HF_HOME` sur un autre disque |
| `memory allocation failed` au chargement | RAM insuffisante (CPU) | fermer les applications, `low_cpu_mem_usage=True` + `pip install accelerate`, augmenter le fichier d'échange |
| `Dataset scripts are no longer supported` | `datasets` >= 4.0 | utiliser le téléchargement direct fastai (déjà intégré) |
| `unrecognized arguments: -f ...` | argparse dans Jupyter | `parser.parse_known_args()` |
| Résultats tous identiques / incohérents | dataset mono-classe | vérifier le mélange aléatoire (`random.Random(0).shuffle`) |

## Ressources

- [Mistral Multimodal Embed - annonce](https://mistral.ai/news/mistral-multimodal-embed/)
- [Dépôt officiel (GitHub)](https://github.com/mistral/mistral-multimodal-embed)
- [Poids du modèle (Hugging Face)](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B)
- [Imagenette (fastai)](https://github.com/fastai/imagenette)

## Licence

- Code de ce projet : Apache 2.0
- Modèle Clipstral : Apache 2.0 (Mistral AI)
- Dataset Imagenette : Apache 2.0 (fastai)
