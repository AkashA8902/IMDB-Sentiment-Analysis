#!/usr/bin/env python3
"""
runModel.py
Loads savedModel.zip, evaluates on TFDS TEST split, prints loss/accuracy.
"""

import os
import zipfile
import tempfile
import tensorflow as tf
import tensorflow_datasets as tfds

MODEL_ZIP = "savedModel.zip"

def load_saved_model_from_zip(zip_path):
    tmp_dir = tempfile.mkdtemp(prefix="imdb_saved_model_")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(tmp_dir)
    candidate = None
    for f in os.listdir(tmp_dir):
        if f.endswith(".keras") or f.endswith(".h5"):
            candidate = os.path.join(tmp_dir, f)
            break
    if candidate is None:
        for root, _, files in os.walk(tmp_dir):
            for f in files:
                if f.endswith(".keras") or f.endswith(".h5"):
                    candidate = os.path.join(root, f)
                    break
            if candidate:
                break
    if candidate is None:
        raise FileNotFoundError("No .keras/.h5 file found in zip")
    return tf.keras.models.load_model(candidate)

def main():
    if not os.path.exists(MODEL_ZIP):
        raise FileNotFoundError("savedModel.zip not found. Run buildAndTrainIMDBModel.py first.")
    print("[INFO] Loading saved model ...")
    model = load_saved_model_from_zip(MODEL_ZIP)
    print("[INFO] Loading TFDS TEST split ...")
    test_ds = tfds.load("imdb_reviews", split="test", as_supervised=True)
    test_ds = test_ds.batch(64).prefetch(tf.data.AUTOTUNE)
    print("[INFO] Evaluating ...")
    loss, acc = model.evaluate(test_ds, verbose=2)
    print(f"Test Loss: {loss:.4f}")
    print(f"Test Accuracy: {acc:.4f}")

if __name__ == "__main__":
    main()
