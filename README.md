<div align="center">

# 🎭 Détection d'émotions faciales

**Un CNN Keras entraîné sur FER-2013, couplé à la détection de visages d'OpenCV, pour reconnaître 7 émotions en temps réel.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3-D00000?logo=keras&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Haar-5C3EE8?logo=opencv&logoColor=white)
![Tests](https://img.shields.io/badge/tests-24%20passed-2EA44F)
![Licence](https://img.shields.io/badge/licence-MIT-blue)

</div>

---

## ✨ Aperçu

<p align="center"><img src="docs/img/demo.jpg" width="520" alt="Exemple de détection : visage encadré avec l'émotion prédite et la confiance"></p>

```text
$ python -m emotions.detector --image docs/img/demo_entree.jpg --sortie docs/img/demo.jpg
visage (176, 65, 97, 97) -> happy (98%)
Image enregistrée : docs/img/demo.jpg
```

*Photo : Eileen Collins, NASA (domaine public), fournie par scikit-image.*

## 🎯 Fonctionnalités

- 📷 **Temps réel** : webcam, fichier vidéo ou simple image fixe (pas besoin de caméra pour essayer)
- 😀 **7 émotions** : colère, dégoût, peur, joie, neutre, tristesse, surprise, avec un score de confiance
- 👥 **Plusieurs visages** par image, analysés en un seul appel au modèle
- 🧪 **Reproductible** : entraînement, évaluation et 24 tests automatisés
- 🛠️ **Script de préparation d'images** pour enrichir une classe avec tes propres photos

## 🧠 Comment ça marche

```mermaid
flowchart LR
    A[Image / webcam] --> B[Détection du visage<br/>cascade de Haar]
    B --> C[Vignette 48×48<br/>niveaux de gris]
    C --> D[CNN<br/>4 blocs convolutifs]
    D --> E[Émotion + confiance]
```

**Le CNN** reprend l'architecture du projet d'origine (4 blocs de convolution 32 → 64 → 128 → 256, puis une couche dense de 512 neurones, 1,6 million paramètres). La normalisation des pixels et l'augmentation de données (miroir, rotation, zoom) sont des *couches du modèle* : elles sont sauvegardées avec lui et ne peuvent plus être oubliées à l'inférence.

## 📦 Jeu de données

Le projet utilise **FER-2013** (35 887 images 48×48 en niveaux de gris, 7 classes), à télécharger séparément : il est trop volumineux pour GitHub. La version Kaggle « fer2013 » organisée en dossiers convient.

```text
data/
├── train/   angry/  disgust/  fear/  happy/  neutral/  sad/  surprise/
└── test/    angry/  disgust/  fear/  happy/  neutral/  sad/  surprise/
```

| Classe | Entraînement | Test |
|---|---:|---:|
| angry | 3 995 | 958 |
| disgust | 436 | 111 |
| fear | 4 097 | 1 024 |
| happy | 7 215 | 1 774 |
| neutral | 4 965 | 1 233 |
| sad | 4 830 | 1 247 |
| surprise | 3 171 | 831 |

⚠️ Le jeu est **très déséquilibré** (« disgust » est 16 fois plus rare que « happy »). L'entraînement compense avec des poids de classe.

## 🚀 Installation

```bash
git clone https://github.com/<ton-pseudo>/detection-emotions-faciales.git
cd detection-emotions-faciales
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Testé avec Python 3.12, Keras 3.15 et TensorFlow 2.21. Le modèle entraîné (`models/emotion_cnn.keras`, 6 Mo) est fourni : tu peux tester le détecteur sans rien entraîner.

## ▶️ Utilisation

```bash
python -m emotions.detector                          # webcam (q pour quitter)
python -m emotions.detector --video film.mp4
python -m emotions.detector --image photo.jpg --sortie resultat.jpg

python -m emotions.train                             # entraînement (données dans data/)
python -m emotions.evaluate                          # métriques + matrice de confusion
python scripts/prepare_images.py --entree mes_photos --sortie data/train/angry
pytest                                               # tests
```

Utilisation dans ton code :

```python
import cv2
from emotions.detector import DetecteurEmotions

detecteur = DetecteurEmotions()                      # charge models/emotion_cnn.keras
for d in detecteur.analyser(cv2.imread("photo.jpg")):
    print(d.emotion, f"{d.confiance:.0%}", d.boite)
```

## 📊 Résultats

Entraînement sur CPU : 14 époques (interrompu avant l'arrêt automatique, meilleur point conservé), validation prélevée à 10 % sur `train/`. Le jeu de **test n'est utilisé qu'une fois**, pour l'évaluation finale.

**Exactitude sur le test : 55,0 %** (7 178 images).

| Classe | Précision | Rappel | F1 | Images de test |
|---|:---:|:---:|:---:|---:|
| angry | 0,50 | 0,41 | 0,45 | 958 |
| disgust | 0,22 | 0,62 | 0,33 | 111 |
| fear | 0,39 | 0,24 | 0,29 | 1024 |
| happy | 0,81 | 0,77 | 0,79 | 1774 |
| neutral | 0,44 | 0,65 | 0,53 | 1233 |
| sad | 0,48 | 0,35 | 0,40 | 1247 |
| surprise | 0,61 | 0,78 | 0,68 | 831 |
| **Moyenne (macro)** | 0,49 | 0,54 | **0,50** | 7178 |

<p align="center"><img src="docs/img/matrice_confusion.png" width="520" alt="Matrice de confusion"></p>

<p align="center"><img src="docs/img/courbes.png" width="640" alt="Courbes d'apprentissage"></p>

**Ce qui marche.** La joie (F1 0,79) et la surprise (0,68) sont les mieux reconnues : leurs expressions sont les plus marquées. **Ce qui est difficile.** La peur (rappel 0,24) et la tristesse (0,35) sont souvent prises pour une autre émotion : 32 % des visages tristes sont classés « neutre », et 18 % des visages apeurés « surprise ». Le dégoût a un bon rappel (0,62) mais une faible précision (0,22) : avec seulement 111 images de test et des poids de classe élevés, le modèle en prédit trop.

**Effet du prétraitement à l'inférence.** Appliquer une égalisation d'histogramme aux vignettes avant la prédiction *dégrade* l'exactitude : 54,9 % sans prétraitement, 52,1 % avec flou puis égalisation, 49,5 % avec égalisation seule (mesuré sur les images de test 48×48, donc approximation de ce que fait une webcam). Le détecteur n'égalise donc l'image que pour **trouver** le visage ; la classification utilise la vignette grise d'origine, comme à l'entraînement.

**Entraînement incomplet.** L'entraînement a été interrompu à l'époque 14 sur 20 prévues, avant l'arrêt automatique ; la perte de validation baissait encore et le meilleur point a été conservé. Un entraînement plus long (idéalement sur GPU) devrait donner de meilleurs résultats : c'est une hypothèse, pas une mesure.

> **Repères.** Sur FER-2013, la performance humaine est estimée à 65 ± 5 % (Goodfellow et al., 2013), et les travaux publiés se situent entre 65 % et 73 % environ. Ces résultats ont été obtenus sur CPU, avec un entraînement court : ils servent de base reproductible, pas de record.

<details>
<summary>Essais préliminaires (2 époques, une seule graine : indicatifs)</summary>

| Variante | Exactitude de validation |
|---|:---:|
| Pixels bruts 0-255, sans normalisation (version d'origine) | 35,9 % |
| Normalisation /255 | 42,5 % |
| Normalisation /255, learning rate 3·10⁻⁴ | 39,4 % |
| Normalisation /255 + batch norm après chaque convolution *(retenue)* | 47,8 % |

</details>

## 🔧 Ce qui a été corrigé par rapport aux scripts d'origine

| Fichier | Problème | Correction |
|---|---|---|
| `traitement.py` | Une image **sans visage** était enregistrée comme copie du visage précédent (étiquettes fausses) | Image ignorée et signalée ; le plus grand visage est gardé |
| `traitement.py` / `detecteur.py` | Découpes différentes (+15 px / −15 px) entre préparation et inférence | Une seule fonction `extraire_visage`, marge symétrique |
| `detecteur.py` | Plantage quand la caméra ne renvoie plus d'image ; cascade rechargée à chaque image | Test avant traitement ; cascade chargée une fois ; `finally` pour libérer la caméra |
| `model.py` | `keras.api.callbacks` n'existe plus dans les versions récentes | `keras.callbacks` |
| `model.py` | Test utilisé comme validation (résultats optimistes) | Validation prélevée sur `train/` |
| `model.py` | Aucune normalisation, augmentation ni pondération des classes | Couches intégrées au modèle ; poids de classe |
| `model.py` | `model.json` enregistré mais `model0.json` chargé ; chemin Windows en dur | Un seul fichier `.keras`, chemins relatifs |
| `model.py` | `plt.show()` avant `savefig` : image enregistrée généralement vide | `savefig` d'abord |

## 🗂️ Structure du projet

```text
detection-emotions-faciales/
├── emotions/
│   ├── config.py         # classes, chemins, couleurs
│   ├── model.py          # architecture du CNN
│   ├── data.py           # chargement, validation, poids de classe
│   ├── train.py          # entraînement
│   ├── evaluate.py       # métriques et matrice de confusion
│   ├── preprocess.py     # détection et découpe des visages
│   └── detector.py       # webcam / vidéo / image
├── scripts/prepare_images.py
├── models/               # emotion_cnn.keras + cascade de Haar
├── tests/                # 24 tests pytest
└── docs/img/
```

## ⚠️ Limites et usage responsable

- Le modèle reconnaît des **expressions du visage**, pas ce que la personne ressent vraiment.
- FER-2013 contient des étiquettes bruitées et peu de diversité (âges, origines, éclairages) : les performances baissent sur des conditions différentes.
- La cascade de Haar détecte surtout les visages de face et bien éclairés.
- Ne pas utiliser pour prendre des décisions concernant des personnes (recrutement, évaluation, surveillance).

## 🛣️ Pistes d'amélioration

- [ ] Transfert d'apprentissage (MobileNet, EfficientNet) pour dépasser les 65 %
- [ ] Détecteur de visages plus robuste (DNN d'OpenCV, MediaPipe)
- [ ] Lissage des prédictions dans le temps pour éviter le clignotement
- [ ] Tester sur un jeu plus récent et plus varié (AffectNet, RAF-DB)

## 📚 Crédits

- **FER-2013** : Goodfellow et al., *Challenges in Representation Learning: A report on three machine learning contests*, 2013 ([arXiv:1307.0414](https://arxiv.org/abs/1307.0414)).
- **Cascade de Haar** : Rainer Lienhart, distribuée avec [OpenCV](https://opencv.org) (Intel License Agreement, en-tête du fichier).
- **Photo de démonstration** : NASA, domaine public, via scikit-image.

## 👤 Auteur

**Tangou Ntchanga Yvan** · Université de Douala · 2025

## 📄 Licence

[MIT](LICENSE)
