"""Constantes partagées par l'entraînement, l'évaluation et le détecteur."""
from __future__ import annotations

from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
CHEMIN_MODELE = RACINE / "models" / "emotion_cnn.keras"
CHEMIN_CASCADE = RACINE / "models" / "haarcascade_frontalface_default.xml"
DOSSIER_DONNEES = RACINE / "data"

TAILLE_IMAGE = (48, 48)

# Ordre alphabétique des dossiers : c'est celui que Keras donne aux classes
# avec image_dataset_from_directory. Il ne doit JAMAIS changer sans réentraîner.
CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
LIBELLES_FR = {
    "angry": "colère", "disgust": "dégoût", "fear": "peur", "happy": "joie",
    "neutral": "neutre", "sad": "tristesse", "surprise": "surprise",
}
# Couleurs BGR (OpenCV) pour l'affichage.
COULEURS = {
    "angry": (60, 60, 220), "disgust": (60, 160, 60), "fear": (200, 90, 150),
    "happy": (40, 190, 240), "neutral": (170, 170, 170), "sad": (200, 130, 60),
    "surprise": (230, 200, 40),
}
