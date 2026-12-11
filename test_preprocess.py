from pathlib import Path

import cv2
import numpy as np
import pytest

from emotions.config import TAILLE_IMAGE
from emotions.preprocess import charger_cascade, detecter_visages, en_gris, extraire_visage, vers_batch

PHOTO = Path(__file__).parent / "assets" / "visage.jpg"


def test_extraire_visage_donne_48x48():
    gris = np.random.randint(0, 255, (300, 400), dtype=np.uint8)
    assert extraire_visage(gris, (100, 80, 120, 140)).shape == TAILLE_IMAGE


@pytest.mark.parametrize("boite", [(0, 0, 60, 60), (350, 250, 100, 100), (-20, -20, 80, 80)])
def test_extraire_visage_borde_l_image(boite):
    gris = np.random.randint(0, 255, (300, 400), dtype=np.uint8)
    assert extraire_visage(gris, boite).shape == TAILLE_IMAGE


def test_extraire_visage_hors_image():
    with pytest.raises(ValueError):
        extraire_visage(np.zeros((100, 100), np.uint8), (500, 500, 40, 40))


def test_vers_batch_forme_et_echelle():
    lot = vers_batch([np.full(TAILLE_IMAGE, 255, np.uint8)] * 2)
    assert lot.shape == (2, 48, 48, 1) and lot.dtype == np.float32 and lot.max() == 255  # le modèle divise par 255


def test_en_gris_accepte_gris_et_couleur():
    couleur = np.zeros((10, 10, 3), np.uint8)
    assert en_gris(couleur).ndim == 2 and en_gris(en_gris(couleur)).ndim == 2


def test_detection_sur_une_vraie_photo():
    boites = detecter_visages(en_gris(cv2.imread(str(PHOTO))), charger_cascade())
    assert len(boites) == 1
    x, y, w, h = boites[0]
    assert x >= 0 and y >= 0 and w >= 40 and h >= 40


def test_aucun_visage_sur_image_vide():
    assert detecter_visages(np.full((300, 300), 128, np.uint8), charger_cascade()) == []


def test_cascade_introuvable(tmp_path):
    with pytest.raises(FileNotFoundError):
        charger_cascade(tmp_path / "absent.xml")
