from pathlib import Path

import cv2
import numpy as np
import pytest

from emotions.config import CLASSES
from emotions.detector import DetecteurEmotions
from emotions.model import construire_modele

PHOTO = Path(__file__).parent / "assets" / "visage.jpg"


@pytest.fixture(scope="module")
def detecteur(tmp_path_factory):
    chemin = tmp_path_factory.mktemp("modele") / "test.keras"
    construire_modele(augmentation=False).save(chemin)  # modèle non entraîné : on teste la plomberie
    return DetecteurEmotions(chemin)


def test_analyse_une_photo(detecteur):
    detections = detecteur.analyser(cv2.imread(str(PHOTO)))
    assert len(detections) == 1
    d = detections[0]
    assert d.emotion in CLASSES and 0.0 <= d.confiance <= 1.0
    assert sum(d.probabilites.values()) == pytest.approx(1.0, abs=1e-4)


def test_image_sans_visage(detecteur):
    assert detecteur.analyser(np.full((300, 300, 3), 128, np.uint8)) == []


def test_annotation_conserve_la_taille_et_l_original(detecteur):
    image = cv2.imread(str(PHOTO))
    copie = image.copy()
    sortie = DetecteurEmotions.annoter(image, detecteur.analyser(image))
    assert sortie.shape == image.shape and (image == copie).all() and (sortie != image).any()


def test_modele_absent(tmp_path):
    with pytest.raises(FileNotFoundError, match="Modèle introuvable"):
        DetecteurEmotions(tmp_path / "absent.keras")
