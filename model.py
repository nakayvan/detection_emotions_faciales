"""Architecture du CNN (celle du projet d'origine) + corrections.

Différences avec la version d'origine :
- la normalisation des pixels (0-255 -> 0-1) est une couche du modèle : elle est
  donc sauvegardée avec lui et ne peut plus être oubliée à l'inférence ;
- l'augmentation de données (miroir, rotation, zoom) est aussi une couche, active
  uniquement pendant l'entraînement ;
- une normalisation par lots (BatchNormalization) suit chaque convolution : sur 2 époques
  d'essai, la précision de validation passe de 42,5 % à 47,8 % (une seule graine : indicatif).
"""
from __future__ import annotations

import keras
from keras import layers

from .config import CLASSES, TAILLE_IMAGE


def construire_modele(augmentation: bool = True) -> keras.Model:
    entree = keras.Input(shape=(*TAILLE_IMAGE, 1), name="image")
    x = layers.Rescaling(1.0 / 255, name="normalisation")(entree)

    if augmentation:
        x = layers.RandomFlip("horizontal", name="miroir")(x)
        x = layers.RandomRotation(0.08, name="rotation")(x)
        x = layers.RandomZoom(0.1, name="zoom")(x)

    # 4 blocs convolutifs : (filtres, dropout) — structure du projet d'origine
    for filtres, dropout in [(32, 0.0), (64, 0.0), (128, 0.2), (256, 0.2)]:
        x = layers.Conv2D(filtres, (3, 3), padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D((2, 2))(x)
        if dropout:
            x = layers.Dropout(dropout)(x)

    x = layers.BatchNormalization()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    sortie = layers.Dense(len(CLASSES), activation="softmax", name="emotions")(x)
    return keras.Model(entree, sortie, name="cnn_emotions")
