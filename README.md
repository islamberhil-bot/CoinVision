# CoinVision

## Object Detection and Counting with Classical Computer Vision

Projet academique - EMSI Rabat - 2026-2027.

## 1. Presentation et objectifs

CoinVision est une application de detection, de localisation
et de comptage automatique de pieces de monnaie.

Elle utilise exclusivement des methodes classiques de vision
par ordinateur, sans Deep Learning.

## 2. Dataset

Eurocoins Images Object Detection :
https://www.kaggle.com/datasets/bastianberle/eurocoins-images-object-detection

91 images avec annotations Pascal VOC XML.

| Ensemble | Images | Objets |
|---|---:|---:|
| Train | 63 | 545 |
| Validation | 14 | 154 |
| Test | 14 | 112 |
| Total | 91 | 811 |

## 3. Architecture

```mermaid
flowchart TD
    A[Image originale] --> B[Redimensionnement]
    B --> C[Niveaux de gris]
    C --> D[Filtrage gaussien]
    D --> E[Seuillage adaptatif]
    E --> F[Morphologie mathematique]
    F --> G[Watershed]
    G --> H[Extraction des contours]
    H --> I[Filtrage geometrique]
    D --> J[Hough Circles]
    I --> K[Fusion IoU]
    J --> K
    K --> L[Post-traitement IoM]
    L --> M[Detection et comptage]
    M --> N[Application Streamlit]
```

## 4. Methodes utilisees

### Pretraitement

- Conversion en niveaux de gris.
- Filtres moyen, gaussien, median et bilateral.

### Segmentation

- Seuillage global et Otsu.
- Seuillage adaptatif Mean et Gaussian.
- Operations morphologiques.
- Transformee de distance et Watershed.

### Caracteristiques geometriques

- Aire et aire normalisee.
- Perimetre et circularite.
- Bounding boxes et aspect ratio.

### Apprentissage et optimisation

Calibration statistique des seuils par percentiles
a partir des annotations et optimisation sur la validation.

- Grid Search Watershed : 175 configurations.
- Grid Search Hough : 48 configurations.
- Post-traitement : 100 configurations.

### Fusion hybride

Combinaison de Watershed et Hough Circles.
Suppression des doublons par IoU et filtrage final par
aspect ratio, surface relative mediane et IoM.

## 5. Resultats experimentaux

### Validation

| Methode | Precision | Recall | F1-score | MAE |
|---|---:|---:|---:|---:|
| Watershed | 83.56% | 79.22% | 81.33% | 2.14 |
| Hough | 89.66% | 84.42% | 86.96% | 2.36 |
| Hybrid | 82.02% | 94.81% | 87.95% | 2.00 |
| Hybrid Optimized | 93.51% | 93.51% | 93.51% | 1.00 |

### Comparaison exploratoire sur le test initial

| Methode | Precision | Recall | F1-score | MAE |
|---|---:|---:|---:|---:|
| Watershed | 78.13% | 89.29% | 83.33% | 1.57 |
| Hough | 95.10% | 86.61% | 90.65% | 1.29 |
| Hybrid | 77.46% | 98.21% | 86.61% | 2.14 |
| Hybrid Optimized | 88.00% | 98.21% | 92.83% | 1.07 |

Le modele optimise retrouve 110 objets sur 112,
avec 15 faux positifs et 2 faux negatifs.

Certaines images du test ayant ete examinees pendant le
developpement, cette comparaison reste exploratoire.
Une evaluation independante reste necessaire.

## 6. Technologies

Python, OpenCV, NumPy, Pandas, SciPy, Scikit-image,
Matplotlib, Streamlit et KaggleHub.

## 7. Structure du projet

```text
CoinVision/
    data/
    models/
    results/
    prepare_data.py
    pipeline.py
    train.py
    evaluate.py
    compare_hough.py
    hybrid.py
    final_evaluation.py
    app.py
    requirements.txt
    README.md
```

## 8. Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Telechargement du dataset :

```python
import kagglehub

path = kagglehub.dataset_download(
    "bastianberle/eurocoins-images-object-detection"
)

print(path)
```

Adapter si necessaire le chemin dans prepare_data.py.

```powershell
python prepare_data.py
```

Les parametres optimises sont disponibles dans models/.

## 9. Lancement

```powershell
python -m streamlit run app.py
```

Adresse : http://localhost:8501

Quatre modes disponibles :

- Watershed
- Hough Circles
- Hybrid
- Hybrid Optimized

Visualisation des traitements intermediaires,
des performances et export des detections.

## 10. Limites et perspectives

- Sensibilite aux fonds textures.
- Detection d'objets circulaires parasites.
- Difficultes liees aux occultations.
- Absence de reconnaissance des denominations.
- Evaluation sur de nouvelles images independantes.

## 11. Cadre academique

EMSI Rabat
Module : Computer Vision
Annee universitaire : 2026-2027
