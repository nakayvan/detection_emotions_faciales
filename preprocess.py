"""Détection de visages et préparation des vignettes 48x48.

Les MÊMES fonctions servent à construire des images d'entraînement
(scripts/prepare_images.py) et à l'inférence (detector.py) : le modèle voit donc
des visages découpés de la même façon dans les deux cas.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .config import CHEMIN_CASCADE, TAILLE_IMAGE


def charger_cascade(chemin: str | Path = CHEMIN_CASCADE) -> cv2.CascadeClassifier:
    chemin = Path(chemin)
    if not chemin.exists():
        raise FileNotFoundError(f"Cascade de Haar introuvable : {chemin}")
    cascade = cv2.CascadeClassifier(str(chemin))
    if cascade.empty():
        raise ValueError(f"Cascade de Haar illisible : {chemin}")
    return cascade


def en_gris(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def detecter_visages(gris: np.ndarray, cascade: cv2.CascadeClassifier) -> list[tuple[int, int, int, int]]:
    """Boîtes (x, y, w, h). La détection se fait sur une image lissée et égalisée
    (plus fiable) ; la classification, elle, utilise l'image grise d'origine."""
    pour_detection = cv2.equalizeHist(cv2.GaussianBlur(gris, (3, 3), 0))
    boites = cascade.detectMultiScale(pour_detection, scaleFactor=1.2, minNeighbors=6,
                                      minSize=(40, 40), maxSize=(450, 450))
    return [tuple(int(v) for v in b) for b in boites]


def extraire_visage(gris: np.ndarray, boite: tuple[int, int, int, int], marge: float = 0.1) -> np.ndarray:
    """Découpe un carré centré sur la boîte (marge symétrique), borné à l'image, puis 48x48."""
    x, y, w, h = boite
    cx, cy = x + w / 2, y + h / 2
    demi = max(w, h) * (1 + 2 * marge) / 2
    x0, x1 = int(max(0, round(cx - demi))), int(min(gris.shape[1], round(cx + demi)))
    y0, y1 = int(max(0, round(cy - demi))), int(min(gris.shape[0], round(cy + demi)))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Boîte en dehors de l'image")
    return cv2.resize(gris[y0:y1, x0:x1], TAILLE_IMAGE, interpolation=cv2.INTER_AREA)


def vers_batch(visages: list[np.ndarray]) -> np.ndarray:
    """(n, 48, 48, 1) en float32 dans [0, 255] : le modèle divise lui-même par 255."""
    return np.asarray(visages, dtype=np.float32)[..., np.newaxis]
