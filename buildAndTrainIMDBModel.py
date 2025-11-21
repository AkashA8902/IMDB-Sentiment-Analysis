#!/usr/bin/env python3
"""
buildAndTrainIMDBModel.py

Trains an IMDB sentiment model using ONLY the training split from TFDS.
Saves a self-contained Keras SavedModel (including preprocessing) and zips it.
"""

import os
import zipfile
import tensorflow as tf
import tensorflow_datasets as tfds

AUTOTUNE = tf.data.AUTOTUNE
BATCH_SIZE = 64
EPOCHS = 5
MAX_TOKENS = 20000
SEQUENCE_LENGTH = 300
MODEL_DIR = "saved_model_dir"
MODEL_ZIP = "savedModel.zip"
MODEL_FILENAME = "imdb_model.keras"

def prepare_datasets():
    builder = tfds.builder("imdb_reviews")
    builder.download_and_prepare()
    info = builder.info
    train_size = info.splits["train"].num_examples
    train_count = int(train_size * 0.8)
    train_ds = tfds.load("imdb_reviews", split=f"train[:{train_count}]", as_supervised=True)
    val_ds = tfds.load("imdb_reviews", split=f"train[{train_count}:]", as_supervised=True)
    train_ds = train_ds.shuffle(10000).batch(BATCH_SIZE).prefetch(AUTOTUNE)
    val_ds = val_ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    return train_ds, val_ds

def build_vectorizer(train_text_ds):
    vectorize = tf.keras.layers.TextVectorization(
        max_tokens=MAX_TOKENS,
        output_mode="int",
        output_sequence_length=SEQUENCE_LENGTH,
        standardize="lower_and_strip_punctuation",
    )
    text_only = train_text_ds.map(lambda x, y: x)
    vectorize.adapt(text_only)
    return vectorize

def build_model(vectorize_layer):
    inputs = tf.keras.Input(shape=(1,), dtype=tf.string, name="text")
    x = vectorize_layer(inputs)
    x = tf.keras.layers.Embedding(input_dim=MAX_TOKENS, output_dim=128, mask_zero=True)(x)
    x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64, return_sequences=True))(x)
    x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(32))(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
    return model

def main():
    print("[INFO] Preparing datasets ...")
    train_ds, val_ds = prepare_datasets()
    print("[INFO] Building TextVectorization layer ...")
    vectorizer = build_vectorizer(train_ds)
    print("[INFO] Building model ...")
    model = build_model(vectorizer)
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, MODEL_FILENAME)
    print(f"[INFO] Saving model to {model_path}")
    model.save(model_path)
    print("[INFO] Verifying reload ...")
    reloaded = tf.keras.models.load_model(model_path)
    _ = reloaded.predict(tf.constant([["this movie was amazing!"], ["this movie was terrible..."]]))
    print(f"[INFO] Zipping saved model to {MODEL_ZIP}")
    with zipfile.ZipFile(MODEL_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(MODEL_DIR):
            for f in files:
                full = os.path.join(root, f)
                arc = os.path.relpath(full, MODEL_DIR)
                zf.write(full, arcname=arc)
    print("[DONE] Created savedModel.zip")

if __name__ == "__main__":
    main()
