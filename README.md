# Animals-10 : CNN de zéro et transfert d'apprentissage

## Objectif
Comparer un CNN entraîné de zéro (`SmallCNN`) et [MobileNet-V3 Small](https://www.google.com/url?q=https%3A%2F%2Fdocs.pytorch.org%2Fvision%2Fstable%2Fmodels.html) préentraîné sur les dix classes du jeu de données [Animals-10](https://www.google.com/url?q=https%3A%2F%2Fwww.kaggle.com%2Fdatasets%2Falessiocorrado99%2Fanimals10). L'étude porte sur la convergence, les performances par classe et le coût d'entraînement.

## Dataset
- Source : [Kaggle — Animals-10 (Alessio Corrado)](https://www.google.com/url?q=https%3A%2F%2Fwww.kaggle.com%2Fdatasets%2Falessiocorrado99%2Fanimals10)
- Corpus : **26 179** images réparties en dix classes (`cane` / Chien, `cavallo` / Cheval, `elefante` / Éléphant, `farfalla` / Papillon, `gallina` / Poule, `gatto` / Chat, `mucca` / Vache, `pecora` / Mouton, `ragno` / Araignée, `scoiattolo` / Écureuil)
- Qualité vérifiée : **0** image corrompue, **0** groupe de doublons MD5 ; modes PIL observés : `RGB` (26 128), `RGBA` (49), `L` (1), `CMYK` (1)
- Déséquilibre initial : rapport max/min de **3,36** (Chien : 4 863, Éléphant : 1 446)
- Téléchargement via [KaggleHub](https://github.com/Kaggle/kagglehub#download-dataset) (`alessiocorrado99/animals10`, chemin attendu `/kaggle/input/animals10/raw-img`) ou adaptation de `DATA_ROOT` dans le notebook.

## Protocole
- Graine : `42`
- Partitions stratifiées : **70 %** entraînement (18 325), **15 %** validation (3 927), **15 %** test (3 927)
- Images : **224 × 224** pixels (redimensionnement initial 256 px pour l'évaluation)
- Batch size : **32** (`num_workers=0`, `pin_memory=True` sur CUDA)
- Maximum : **10** époques
- Arrêt anticipé : patience de **3** époques sur le F1 macro de validation
- Augmentation aléatoire uniquement sur le train (`RandomResizedCrop`, `RandomHorizontalFlip`, `RandomRotation`, `ColorJitter` + normalisation ImageNet)
- Prétraitement déterministe sur la validation et le test (`Resize(256)` + `CenterCrop(224)` + `ToTensor()` + `Normalize(MEAN, STD)`)
- Mêmes partitions pour tous les modèles (`artifacts/split.csv`, `artifacts/class_to_idx.json`)

## Modèles et expériences

| Expérience | Modèle | Optimiseur | Learning rate | Weight decay | Paramètres entraînables |
| :--- | :--- | :--- | :--- | :--- | :--- |
| A1 | CNN de zéro (`SmallCNN`) | SGD (momentum 0,9) | 0,01 | 1e-4 | 423 082 |
| A2 | CNN de zéro (`SmallCNN`) | Adam | 0,001 | 1e-4 | 423 082 |
| B1 | MobileNet-V3 Small | SGD (momentum 0,9) | 0,01 | 1e-4 | 5 770 |
| B2 | MobileNet-V3 Small | Adam | 0,001 | 1e-4 | 5 770 |

- `SmallCNN` utilise quatre blocs convolutifs avec `BatchNorm2d`, `ReLU`, `MaxPool2d`, `AdaptiveAvgPool2d(1)` et `Dropout(0.3)`.
- Pour le transfert, la base `MobileNet-V3 Small` (`MobileNet_V3_Small_Weights.IMAGENET1K_V1`) est gelée (`requires_grad=False`, `model.features.eval()` pendant l'entraînement) et seule la nouvelle tête à dix classes est entraînée.
- Scheduler : `CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)`.
- Métriques enregistrées à chaque époque sur le train et la validation : loss moyenne par image, accuracy, précision macro, rappel macro et F1 macro (`labels=range(10)`, `zero_division=0`).

## Exécution sur Google Colab
1. Importer `Partie_7_Animals10_Master_IA_Mars2.ipynb` (ou `notebook.ipynb`) dans [Google Colab](https://colab.research.google.com/) avec un GPU activé.
2. Exécuter toutes les cellules dans l'ordre.
3. Laisser le notebook télécharger le dataset via KaggleHub et lancer les quatre expériences (`A1`, `A2`, `B1`, `B2`).
4. Récupérer les dossiers `artifacts/` et `results/` depuis Colab.
5. Copier ces dossiers dans le dossier `cnn-animals10-DevRoyce` de ce dépôt.

Les checkpoints sont sauvegardés dans `checkpoints/` (`.pt`). Ils restent locaux et ne doivent pas être poussés sur GitHub.

Pour réinstaller les dépendances hors Colab :

```bash
python -m pip install -r requirements.txt
