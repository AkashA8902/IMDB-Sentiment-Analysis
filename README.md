# Assignment 6 (IMDB Sentiment) — Submission Package

This package contains the two scripts you must submit plus instructions to generate `savedModel.zip`.

## Files
- `buildAndTrainIMDBModel.py` — trains only on TFDS TRAIN split and creates `savedModel.zip`.
- `runModel.py` — loads `savedModel.zip`, evaluates on TFDS TEST split, prints loss & accuracy.

## Setup
```bash
pip install "tensorflow>=2.12" tensorflow-datasets
```

## Train & Save
```bash
python buildAndTrainIMDBModel.py
```

## Evaluate
```bash
python runModel.py
```
