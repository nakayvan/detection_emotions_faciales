"""Évaluation sur le jeu de test : python -m emotions.evaluate --modele models/emotion_cnn.keras"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import keras
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from .config import CHEMIN_MODELE, CLASSES, DOSSIER_DONNEES
from .data import charger_test


def matrice_confusion_png(matrice: np.ndarray, chemin: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    norm = matrice / matrice.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set(xticks=range(len(CLASSES)), yticks=range(len(CLASSES)), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Émotion prédite", ylabel="Émotion réelle", title="Matrice de confusion (part de chaque classe réelle)")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "#1B2038")
    fig.colorbar(im, fraction=0.046); fig.tight_layout()
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin, dpi=160); plt.close(fig)


def evaluer(modele: keras.Model, dossier: Path) -> dict:
    test = charger_test(dossier)
    y_vrai = np.concatenate([np.argmax(y, axis=1) for _, y in test])
    y_pred = np.argmax(modele.predict(test, verbose=0), axis=1)
    rapport = classification_report(y_vrai, y_pred, target_names=CLASSES, output_dict=True, zero_division=0)
    return {"exactitude": float((y_vrai == y_pred).mean()), "rapport": rapport,
            "matrice": confusion_matrix(y_vrai, y_pred, labels=range(len(CLASSES))).tolist()}


def main() -> None:
    p = argparse.ArgumentParser(description="Évalue le modèle sur le jeu de test")
    p.add_argument("--modele", type=Path, default=CHEMIN_MODELE)
    p.add_argument("--donnees", type=Path, default=DOSSIER_DONNEES)
    p.add_argument("--sortie", type=Path, default=Path("docs/img"), help="dossier des figures et métriques")
    args = p.parse_args()

    res = evaluer(keras.models.load_model(args.modele), args.donnees)
    print(f"Exactitude sur le test : {res['exactitude']:.2%}\n")
    print(f"{'classe':10} {'précision':>9} {'rappel':>8} {'F1':>6} {'effectif':>9}")
    for c in CLASSES:
        r = res["rapport"][c]
        print(f"{c:10} {r['precision']:9.2f} {r['recall']:8.2f} {r['f1-score']:6.2f} {int(r['support']):9d}")
    args.sortie.mkdir(parents=True, exist_ok=True)
    matrice_confusion_png(np.array(res["matrice"]), args.sortie / "matrice_confusion.png")
    (args.sortie / "metriques.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"\nFigures enregistrées dans {args.sortie}/")


if __name__ == "__main__":
    main()
