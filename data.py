"""Chargement du jeu de données (dossiers train/ et test/, un sous-dossier par émotion)."""
from __future__ import annotations

from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from .config import CLASSES, TAILLE_IMAGE

AUTOTUNE = tf.data.AUTOTUNE


def _verifier_classes(noms: list[str]) -> None:
    if list(noms) != CLASSES:
        raise ValueError(
            f"Classes trouvées {list(noms)} différentes de celles attendues {CLASSES}. "
            "Vérifie les noms des sous-dossiers (angry, disgust, fear, happy, neutral, sad, surprise)."
        )


def charger_entrainement(dossier: Path, batch: int = 64, part_validation: float = 0.1, graine: int = 42):
    """Renvoie (train, validation) : la validation est prélevée sur train/, jamais sur test/."""
    train, val = keras.utils.image_dataset_from_directory(
        Path(dossier) / "train", image_size=TAILLE_IMAGE, batch_size=batch, color_mode="grayscale",
        label_mode="categorical", validation_split=part_validation, subset="both", seed=graine,
    )
    _verifier_classes(train.class_names)
    return train.cache().prefetch(AUTOTUNE), val.cache().prefetch(AUTOTUNE)


def charger_test(dossier: Path, batch: int = 64):
    """Jeu de test, non mélangé (indispensable pour comparer prédictions et étiquettes)."""
    test = keras.utils.image_dataset_from_directory(
        Path(dossier) / "test", image_size=TAILLE_IMAGE, batch_size=batch, color_mode="grayscale",
        label_mode="categorical", shuffle=False,
    )
    _verifier_classes(test.class_names)
    return test.prefetch(AUTOTUNE)


def poids_des_classes(dossier: Path) -> dict[int, float]:
    """Poids « équilibrés » : n / (k * effectif). Compense le déséquilibre (ex. disgust)."""
    effectifs = np.array([len(list((Path(dossier) / "train" / c).glob("*"))) for c in CLASSES], dtype=float)
    poids = effectifs.sum() / (len(CLASSES) * effectifs)
    return {i: float(p) for i, p in enumerate(poids)}
