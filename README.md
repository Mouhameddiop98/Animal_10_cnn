# Animals-10 : CNN de zéro vs transfert d'apprentissage (`MobileNet-V3 Small`)

Projet du **Master IA (cohorte de mars)** comparant un réseau convolutif entraîné de zéro (`SmallCNN`) et un modèle préentraîné ([MobileNet-V3 Small](https://www.google.com/url?q=https%3A%2F%2Fdocs.pytorch.org%2Fvision%2Fstable%2Fmodels.html)) sur les 10 classes du jeu de données [Animals-10](https://www.google.com/url?q=https%3A%2F%2Fwww.kaggle.com%2Fdatasets%2Falessiocorrado99%2Fanimals10).

---

## En bref
- **Meilleur modèle sur le test (3 927 images)** : **B1 (MobileNet-V3 Small + SGD)** avec **0,9474 de F1 macro** et **95,34 % d'accuracy**, contre **0,6386** et **68,17 %** pour **A2 (SmallCNN + Adam)**.
- **Temps d'entraînement** : **1 343,9 s** pour B1 contre **1 748,7 s** pour A2 (rapport **0,77**).
- **Reproductibilité** : partitions stratifiées figées (`artifacts/split.csv`), graine `42`, réinitialisation complète entre chaque expérience (`A1`, `A2`, `B1`, `B2`).

---

## Dataset et qualité des données
- **Source** : [Kaggle — Animals-10 (Alessio Corrado)](https://www.google.com/url?q=https%3A%2F%2Fwww.kaggle.com%2Fdatasets%2Falessiocorrado99%2Fanimals10) (`alessiocorrado99/animals10`, dossier attendu `raw-img/`).
- **Volume** : **26 179 images** réparties en 10 classes (noms de dossiers en italien, étiquettes de travail en français) :

| Dossier | Classe | Total | Train (70 %) | Val (15 %) | Test (15 %) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `cane` | Chien | 4 863 | 3 404 | 729 | 730 |
| `ragno` | Araignée | 4 821 | 3 375 | 723 | 723 |
| `gallina` | Poule | 3 098 | 2 169 | 464 | 465 |
| `cavallo` | Cheval | 2 623 | 1 836 | 394 | 393 |
| `farfalla` | Papillon | 2 112 | 1 478 | 317 | 317 |
| `mucca` | Vache | 1 866 | 1 306 | 280 | 280 |
| `scoiattolo` | Écureuil | 1 862 | 1 303 | 280 | 279 |
| `pecora` | Mouton | 1 820 | 1 274 | 273 | 273 |
| `gatto` | Chat | 1 668 | 1 168 | 250 | 250 |
| `elefante` | Éléphant | 1 446 | 1 012 | 217 | 217 |

- **Audit** : **0** image corrompue, **0** doublon MD5 ; modes PIL : `RGB` (26 128), `RGBA` (49), `L` (1), `CMYK` (1).
- **Déséquilibre** : rapport max/min de **3,36** (un classifieur majoritaire n'atteint que **18,58 %** d'accuracy et **0,0313** de F1 macro, d'où l'usage du **F1 macro**).
- **Téléchargement** : via [KaggleHub](https://github.com/Kaggle/kagglehub#download-dataset) dans le notebook, ou placement manuel dans `data/animals10/raw-img/`.

---

## Protocole expérimental
- **Graine** : `42` (`random`, `numpy`, `torch`, `cuda`, `cudnn.deterministic=True`, `cudnn.benchmark=False`).
- **Résolution & lots** : `224 × 224` px, `batch_size=32`, `num_workers=0`, `pin_memory=True` sur CUDA.
- **Budget** : max **10 époques**, arrêt anticipé patience **3** sur le F1 macro de validation, scheduler `CosineAnnealingLR(T_max=10)`.
- **Prétraitement (sans fuite)** :
  - **Train** : `RandomResizedCrop(224, scale=(0.6, 1.0), ratio=(0.85, 1.18))`, `RandomHorizontalFlip(0.5)`, `RandomRotation(10)`, `ColorJitter(0.15, 0.15, 0.15)`, normalisation ImageNet.
  - **Val / Test** : `Resize(256)` → `CenterCrop(224)` → normalisation ImageNet (3 instances `ImageFolder` distinctes).
- **Métriques** : loss moyenne par image, accuracy, précision/rappel/F1 macro (`labels=range(10)`, `zero_division=0`) calculés sur l'ensemble de l'époque.

---

## Modèles et expériences

| Exp. | Famille | Architecture / Gel | Optimiseur | LR | Weight decay | Params entraînables |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **A1** | CNN de zéro | `SmallCNN` (4 blocs Conv+BN+ReLU+Pool, Dropout 0,3) | SGD (momentum 0,9) | 0,01 | 1e-4 | 423 082 |
| **A2** | CNN de zéro | `SmallCNN` | Adam | 0,001 | 1e-4 | 423 082 |
| **B1** | Transfert | `MobileNet_V3_Small_Weights.IMAGENET1K_V1` (base gelée, `features.eval()`) | SGD (momentum 0,9) | 0,01 | 1e-4 | 5 770 |
| **B2** | Transfert | `MobileNet_V3_Small_Weights.IMAGENET1K_V1` (base gelée, `features.eval()`) | Adam | 0,001 | 1e-4 | 5 770 |

---

## Exécution et structure du dépôt

```text
cnn-animals10-<NomPrenom>/
├── notebook.ipynb          # Partie_7_Animals10_Master_IA_Mars2.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── artifacts/
│   ├── split.csv
│   └── class_to_idx.json
└── results/
    ├── experiments_summary.csv
    ├── history_{A1,A2,B1,B2}.csv
    ├── test_metrics.csv
    ├── per_class_metrics.csv
    ├── analysis.md
    ├── errors_{A2,B1}.md
    ├── curves_{A1,A2,B1,B2}.png
    ├── confusion_{A2,B1}.png
    └── errors_{A2,B1}.png
