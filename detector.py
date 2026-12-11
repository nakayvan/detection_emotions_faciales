"""Détection d'émotions en temps réel (webcam), sur une vidéo ou sur une image.

    python -m emotions.detector                       # webcam
    python -m emotions.detector --video film.mp4
    python -m emotions.detector --image photo.jpg --sortie resultat.jpg
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import keras
import numpy as np

from .config import CHEMIN_CASCADE, CHEMIN_MODELE, CLASSES, COULEURS
from .preprocess import charger_cascade, detecter_visages, en_gris, extraire_visage, vers_batch


@dataclass(frozen=True)
class Detection:
    boite: tuple[int, int, int, int]
    emotion: str
    confiance: float
    probabilites: dict[str, float]


class DetecteurEmotions:
    def __init__(self, chemin_modele: str | Path = CHEMIN_MODELE, chemin_cascade: str | Path = CHEMIN_CASCADE):
        chemin_modele = Path(chemin_modele)
        if not chemin_modele.exists():
            raise FileNotFoundError(
                f"Modèle introuvable : {chemin_modele}\n"
                "Entraîne-le avec « python -m emotions.train » ou place ton fichier .keras dans models/."
            )
        self.modele = keras.models.load_model(chemin_modele)
        self.cascade = charger_cascade(chemin_cascade)  # chargée UNE fois, pas à chaque image

    def analyser(self, image_bgr: np.ndarray) -> list[Detection]:
        gris = en_gris(image_bgr)
        boites = detecter_visages(gris, self.cascade)
        if not boites:
            return []
        batch = vers_batch([extraire_visage(gris, b) for b in boites])
        probas = np.asarray(self.modele(batch, training=False))  # un seul appel pour tous les visages
        resultats = []
        for boite, p in zip(boites, probas):
            i = int(np.argmax(p))
            resultats.append(Detection(boite, CLASSES[i], float(p[i]), {c: float(v) for c, v in zip(CLASSES, p)}))
        return resultats

    @staticmethod
    def annoter(image_bgr: np.ndarray, detections: list[Detection]) -> np.ndarray:
        sortie = image_bgr.copy()
        for d in detections:
            x, y, w, h = d.boite
            couleur = COULEURS[d.emotion]
            cv2.rectangle(sortie, (x, y), (x + w, y + h), couleur, 2)
            etiquette = f"{d.emotion} {d.confiance:.0%}"
            (tw, th), base = cv2.getTextSize(etiquette, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            haut = max(0, y - th - base - 6)
            cv2.rectangle(sortie, (x, haut), (x + tw + 8, haut + th + base + 6), couleur, -1)
            cv2.putText(sortie, etiquette, (x + 4, haut + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        return sortie


def _redimensionner(image: np.ndarray, largeur: int | None) -> np.ndarray:
    if not largeur or image.shape[1] <= largeur:
        return image
    return cv2.resize(image, (largeur, int(image.shape[0] * largeur / image.shape[1])), interpolation=cv2.INTER_AREA)


def boucle_video(detecteur: DetecteurEmotions, source, miroir: bool, largeur: int | None) -> None:
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        sys.exit(f"Impossible d'ouvrir la source vidéo : {source!r}")
    try:
        while True:
            ok, image = capture.read()
            if not ok:  # fin de la vidéo ou caméra débranchée : on teste AVANT de toucher à l'image
                break
            image = _redimensionner(image, largeur)
            if miroir:
                image = cv2.flip(image, 1)
            cv2.imshow("Detection d'emotions (q pour quitter)", DetecteurEmotions.annoter(image, detecteur.analyser(image)))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


def main() -> None:
    p = argparse.ArgumentParser(description="Détection d'émotions faciales")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int, default=0, help="indice de la webcam (défaut : 0)")
    src.add_argument("--video", type=Path, help="fichier vidéo")
    src.add_argument("--image", type=Path, help="image fixe (pas besoin de webcam)")
    p.add_argument("--sortie", type=Path, help="enregistre l'image annotée (avec --image)")
    p.add_argument("--modele", type=Path, default=CHEMIN_MODELE)
    p.add_argument("--largeur", type=int, default=960, help="largeur maximale de traitement (0 = pas de limite)")
    p.add_argument("--sans-miroir", action="store_true", help="webcam : désactive l'effet miroir")
    args = p.parse_args()

    detecteur = DetecteurEmotions(args.modele)
    if args.image:
        image = cv2.imread(str(args.image))
        if image is None:
            sys.exit(f"Image illisible : {args.image}")
        image = _redimensionner(image, args.largeur)
        detections = detecteur.analyser(image)
        for d in detections:
            print(f"visage {d.boite} -> {d.emotion} ({d.confiance:.0%})")
        if not detections:
            print("Aucun visage détecté.")
        resultat = DetecteurEmotions.annoter(image, detections)
        if args.sortie:
            cv2.imwrite(str(args.sortie), resultat)
            print(f"Image enregistrée : {args.sortie}")
        else:
            cv2.imshow("Resultat", resultat); cv2.waitKey(0); cv2.destroyAllWindows()
    elif args.video:
        boucle_video(detecteur, str(args.video), miroir=False, largeur=args.largeur)
    else:
        boucle_video(detecteur, args.camera, miroir=not args.sans_miroir, largeur=args.largeur)


if __name__ == "__main__":
    main()
