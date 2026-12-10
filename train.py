"""Pelatihan reproducible. Secara default mengambil ZIP dari Kaggle."""
import argparse
import csv
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

from heart import ART, CATEGORIES, MISSING_ZERO, NUMERIC, encode, scores

DOWNLOAD = "https://www.kaggle.com/api/v1/datasets/download/fedesoriano/heart-failure-prediction"
SEED = 42


def read_data(local_zip):
    if local_zip:
        payload = Path(local_zip).read_bytes()
    else:
        with urllib.request.urlopen(DOWNLOAD, timeout=60) as response:
            payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        raw = archive.read("heart.csv")
    records = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    if set(records.fieldnames) != set(NUMERIC + list(CATEGORIES) + ["HeartDisease"]):
        raise ValueError("Skema berbeda dari dataset acuan.")
    seen = set()
    rows = []
    for row in records:
        key = tuple(row.values())
        if key not in seen:
            rows.append(row)
            seen.add(key)
    return rows, hashlib.sha256(raw).hexdigest()


def split(y):
    # Reproduces the UTS sklearn stratified split for this dataset.
    rng = np.random.RandomState(SEED)
    train, test = [], []
    for label in [0, 1]:
        indices = rng.permutation(np.flatnonzero(y == label))
        cut = round(0.8 * len(indices))
        train.extend(indices[:cut])
        test.extend(indices[cut:])
    return rng.permutation(train), rng.permutation(test)


def evaluate(y, score):
    positive = score > 0.5  # tie goes to class 0
    tn, fp, fn, tp = [int(np.sum((y == actual) & (positive == predicted)))
                      for actual, predicted in [(0, 0), (0, 1), (1, 0), (1, 1)]]
    pairs = score[y == 1][:, None] - score[y == 0]
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, accuracy=(tn+tp)/len(y),
                precision=tp/(tp+fp), recall=tp/(tp+fn), f1=2*tp/(2*tp+fp+fn),
                auc=float(np.mean((pairs > 0) + 0.5*(pairs == 0))))


def main(local_zip):
    rows, digest = read_data(local_zip)
    y = np.array([int(r["HeartDisease"]) for r in rows], dtype=np.int32)
    if set(y) != {0, 1}:
        raise ValueError("Target harus memuat kelas 0 dan 1.")
    train, test = split(y)
    medians = {key: float(np.median([float(rows[i][key]) for i in train if float(rows[i][key]) > 0]))
               for key in MISSING_ZERO}
    x = encode(rows, medians)
    cv2.setRNGSeed(SEED)
    cv2.setNumThreads(1)
    forest = cv2.ml.RTrees_create()
    forest.setMaxDepth(12)
    forest.setMinSampleCount(4)
    forest.setActiveVarCount(4)
    forest.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 300, 0))
    if not forest.train(x[train], cv2.ml.ROW_SAMPLE, y[train]):
        raise RuntimeError("Pelatihan gagal.")
    ART.mkdir(exist_ok=True)
    forest.save(str(ART / "forest.xml"))
    persisted = cv2.ml.RTrees_load(str(ART / "forest.xml"))
    proba = scores(persisted, x[test])
    np.testing.assert_array_equal(proba, scores(forest, x[test]))
    result = dict(metrics=evaluate(y[test], proba), medians=medians, rows=len(rows),
                  train=len(train), test=len(test), sha256=digest, seed=SEED,
                  opencv=cv2.__version__, numpy=np.__version__,
                  distribution=np.bincount(y).tolist(),
                  zeros={key:sum(float(row[key]) == 0 for row in rows) for key in MISSING_ZERO},
                  bounds={key:[min(float(r[key]) for r in rows if key not in MISSING_ZERO or float(r[key]) > 0),
                               max(float(r[key]) for r in rows)] for key in NUMERIC})
    (ART / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (ART / "holdout.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["index_0_based", "actual", "vote_share_1", "prediction"])
        writer.writerows(zip(test, y[test], proba, (proba > 0.5).astype(int)))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", help="Salinan ZIP Kaggle untuk pelatihan offline")
    main(parser.parse_args().zip)

