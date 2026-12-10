"""Kontrak fitur yang dipakai bersama oleh pelatihan dan aplikasi."""
from pathlib import Path
import json

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
KAGGLE = "https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction"
NUMERIC = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"]
CATEGORIES = {
    "Sex": ["F", "M"],
    "ChestPainType": ["ASY", "ATA", "NAP", "TA"],
    "RestingECG": ["LVH", "Normal", "ST"],
    "ExerciseAngina": ["N", "Y"],
    "ST_Slope": ["Down", "Flat", "Up"],
}
MISSING_ZERO = ["RestingBP", "Cholesterol"]


def encode(rows, medians):
    matrix = []
    for row in rows:
        values = []
        for key in NUMERIC:
            number = float(row[key])
            if key in MISSING_ZERO and number == 0:
                number = medians[key]
            if not np.isfinite(number):
                raise ValueError(f"Nilai tidak valid untuk {key}")
            values.append(number)
        for key, levels in CATEGORIES.items():
            if row[key] not in levels:
                raise ValueError(f"Kategori tidak dikenal untuk {key}")
            values.extend(float(row[key] == level) for level in levels)
        matrix.append(values)
    return np.array(matrix, dtype=np.float32)


def scores(model, matrix):
    votes = model.getVotes(matrix, 0)
    counts = votes[1:]
    positive = list(votes[0]).index(1)
    return counts[:, positive] / counts.sum(axis=1)


def load():
    return (cv2.ml.RTrees_load(str(ART / "forest.xml")),
            json.loads((ART / "evaluation.json").read_text(encoding="utf-8")))

