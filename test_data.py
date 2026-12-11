import pytest

from emotions.config import CLASSES
from emotions.data import _verifier_classes, poids_des_classes


def test_poids_compensent_le_desequilibre(tmp_path):
    effectifs = {c: 10 for c in CLASSES}
    effectifs["disgust"] = 2
    for c, n in effectifs.items():
        dossier = tmp_path / "train" / c
        dossier.mkdir(parents=True)
        for i in range(n):
            (dossier / f"{i}.jpg").write_bytes(b"")
    poids = poids_des_classes(tmp_path)
    assert poids[CLASSES.index("disgust")] > 4 * poids[CLASSES.index("happy")]


def test_classes_inattendues_refusees():
    with pytest.raises(ValueError):
        _verifier_classes(["colere", "joie"])
