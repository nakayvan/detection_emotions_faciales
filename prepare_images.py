"""Prépare des images pour enrichir le jeu d'entraînement (remplace traitement.py).

    python scripts/prepare_images.py --entree anger --sortie data/train/angry

Pour chaque image : détection du visage, découpe 48x48 en niveaux de gris, PNG.
Les images sans visage sont ignorées (et signalées) ; s'il y a plusieurs visages,
le plus grand est conservé.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from emotions.preprocess import charger_cascade, detecter_visages, en_gris, extraire_visage  # noqa: E402

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def preparer(entree: Path, sortie: Path, cascade=None) -> tuple[int, int]:
    """Renvoie (images enregistrées, images ignorées)."""
    cascade = cascade or charger_cascade()
    sortie.mkdir(parents=True, exist_ok=True)
    ok = ignorees = 0
    for chemin in sorted(entree.iterdir()):
        if chemin.suffix.lower() not in EXTENSIONS:
            continue
        image = cv2.imread(str(chemin))
        if image is None:
            print(f"Illisible : {chemin.name}"); ignorees += 1; continue
        gris = en_gris(image)
        boites = detecter_visages(gris, cascade)
        if not boites:
            print(f"Aucun visage : {chemin.name}"); ignorees += 1; continue
        plus_grand = max(boites, key=lambda b: b[2] * b[3])
        cv2.imwrite(str(sortie / f"{chemin.stem}.png"), extraire_visage(gris, plus_grand))
        ok += 1
    return ok, ignorees


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--entree", type=Path, required=True, help="dossier des images d'origine")
    p.add_argument("--sortie", type=Path, required=True, help="dossier de destination (ex. data/train/angry)")
    args = p.parse_args()
    ok, ignorees = preparer(args.entree, args.sortie)
    print(f"{ok} image(s) enregistrée(s), {ignorees} ignorée(s).")


if __name__ == "__main__":
    main()
