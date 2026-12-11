import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from prepare_images import preparer  # noqa: E402

PHOTO = Path(__file__).parent / "assets" / "visage.jpg"


def test_image_sans_visage_ne_reutilise_pas_le_visage_precedent(tmp_path):
    """Régression : l'ancien traitement.py enregistrait, pour une image sans visage,
    le visage de l'image précédente sous le nom de la nouvelle."""
    entree, sortie = tmp_path / "in", tmp_path / "out"
    entree.mkdir()
    shutil.copy(PHOTO, entree / "a_visage.jpg")
    cv2.imwrite(str(entree / "b_vide.jpg"), np.full((300, 300, 3), 128, np.uint8))
    ok, ignorees = preparer(entree, sortie)
    assert (ok, ignorees) == (1, 1)
    assert [p.name for p in sortie.iterdir()] == ["a_visage.png"]


def test_extensions_en_majuscules_acceptees(tmp_path):
    entree, sortie = tmp_path / "in", tmp_path / "out"
    entree.mkdir()
    shutil.copy(PHOTO, entree / "PHOTO.JPG")
    assert preparer(entree, sortie) == (1, 0)
    assert cv2.imread(str(sortie / "PHOTO.png"), cv2.IMREAD_GRAYSCALE).shape == (48, 48)
