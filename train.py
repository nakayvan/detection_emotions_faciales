"""Entraînement : python -m emotions.train --donnees data --epochs 30"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import keras

from .config import CHEMIN_MODELE, DOSSIER_DONNEES
from .data import charger_entrainement, poids_des_classes
from .model import construire_modele


def tracer_courbes(historique: dict, chemin: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")  # pas de fenêtre : on enregistre directement
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (cle, titre) in zip(axes, [("accuracy", "Exactitude"), ("loss", "Perte")]):
        ax.plot(historique[cle], label="entraînement", color="#1F2A5A")
        ax.plot(historique["val_" + cle], label="validation", color="#D9741A")
        ax.set(title=titre, xlabel="époque")
        ax.grid(alpha=.3); ax.legend()
    fig.tight_layout()
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin, dpi=150)  # savefig AVANT show : sinon l'image enregistrée est vide
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Entraîne le CNN de détection d'émotions")
    p.add_argument("--donnees", type=Path, default=DOSSIER_DONNEES, help="dossier contenant train/ et test/")
    p.add_argument("--sortie", type=Path, default=CHEMIN_MODELE)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--patience", type=int, default=6, help="arrêt si la perte de validation stagne")
    p.add_argument("--sans-augmentation", action="store_true")
    p.add_argument("--sans-poids", action="store_true", help="désactive la pondération des classes")
    p.add_argument("--graine", type=int, default=42)
    args = p.parse_args()

    keras.utils.set_random_seed(args.graine)
    train, val = charger_entrainement(args.donnees, args.batch, graine=args.graine)
    modele = construire_modele(augmentation=not args.sans_augmentation)
    modele.compile(optimizer=keras.optimizers.Adam(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])
    modele.summary()

    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        keras.callbacks.ModelCheckpoint(args.sortie, monitor="val_loss", save_best_only=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience, restore_best_weights=True),
    ]
    histo = modele.fit(
        train, validation_data=val, epochs=args.epochs, callbacks=callbacks,
        class_weight=None if args.sans_poids else poids_des_classes(args.donnees),
    )
    tracer_courbes(histo.history, args.sortie.with_suffix(".courbes.png"))
    args.sortie.with_suffix(".historique.json").write_text(json.dumps(histo.history, indent=2))
    print(f"Meilleur modèle : {args.sortie}")


if __name__ == "__main__":
    main()
