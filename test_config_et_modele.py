import numpy as np
import pytest

from emotions.config import CLASSES, COULEURS, LIBELLES_FR, TAILLE_IMAGE
from emotions.model import construire_modele


def test_classes_dans_l_ordre_alphabetique():
    # image_dataset_from_directory range les classes par ordre alphabétique des dossiers
    assert CLASSES == sorted(CLASSES)
    assert set(CLASSES) == set(LIBELLES_FR) == set(COULEURS)


def test_forme_de_sortie_et_probabilites():
    modele = construire_modele(augmentation=False)
    sortie = modele(np.random.rand(3, *TAILLE_IMAGE, 1).astype("float32") * 255, training=False)
    assert sortie.shape == (3, len(CLASSES))
    assert np.allclose(np.asarray(sortie).sum(axis=1), 1.0, atol=1e-5)


def test_la_normalisation_fait_partie_du_modele():
    noms = [c.name for c in construire_modele().layers]
    assert "normalisation" in noms


@pytest.mark.parametrize("augmentation, attendu", [(True, True), (False, False)])
def test_augmentation_optionnelle(augmentation, attendu):
    noms = [c.name for c in construire_modele(augmentation=augmentation).layers]
    assert ("miroir" in noms) is attendu


def test_inference_deterministe_malgre_l_augmentation():
    modele = construire_modele(augmentation=True)
    x = np.random.rand(2, *TAILLE_IMAGE, 1).astype("float32") * 255
    assert np.allclose(modele(x, training=False), modele(x, training=False))
