"""Train the fake news classifier: python model/train.py

Needs train.parquet, validation.parquet and test.parquet in backend/data.
The README says where to get them.
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import LSTM, Bidirectional, Dense, Dropout, Embedding, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.text import Tokenizer

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND)
from utils.preprocessing import clean_text, to_model_input

VOCAB_SIZE = 10000
MAX_LENGTH = 200
MIN_WORDS = 20


def load_articles():
    folder = os.path.join(BACKEND, "data")
    frames = [pd.read_parquet(os.path.join(folder, f"{s}.parquet")) for s in ("train", "validation", "test")]
    df = pd.concat(frames, ignore_index=True)[["text", "label"]].dropna()
    # Rows with no capital letters come from a second source whose labels are
    # unreliable: rumours and conspiracy posts are marked as real.
    df = df[df.text.str.contains("[A-Z]")].copy()
    df["clean"] = df.text.map(clean_text)
    df = df[df.clean.str.split().str.len() >= MIN_WORDS]
    # Remove copies before splitting, so no article is in both training and test.
    # Comparing the opening words also catches lightly edited reposts.
    df["opening"] = df.clean.str.split().str[:30].str.join(" ")
    return df.drop_duplicates("opening").drop_duplicates("clean").reset_index(drop=True)


def build_model():
    return Sequential([
        Input(shape=(MAX_LENGTH,)),
        Embedding(VOCAB_SIZE, 16, mask_zero=True),
        Bidirectional(LSTM(64, return_sequences=True)),
        Dropout(0.5),
        Bidirectional(LSTM(32)),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid"),
    ])


def score(labels, probabilities):
    predicted = (np.asarray(probabilities) >= 0.5).astype(int)
    (fake_ok, fake_missed), (real_missed, real_ok) = confusion_matrix(labels, predicted, labels=[0, 1]).tolist()
    return {
        "accuracy": round(float(accuracy_score(labels, predicted)), 4),
        "fake_caught": round(fake_ok / (fake_ok + fake_missed), 4),
        "real_kept": round(real_ok / (real_ok + real_missed), 4),
    }


def main():
    tf.keras.utils.set_random_seed(42)
    df = load_articles()
    train, rest = train_test_split(df, test_size=0.2, stratify=df.label, random_state=42)
    valid, test = train_test_split(rest, test_size=0.5, stratify=rest.label, random_state=42)
    print(f"{len(train)} training, {len(valid)} validation, {len(test)} test articles", flush=True)

    # A simple model to compare with. Both see only the first MAX_LENGTH words.
    def opening(frame):
        return frame.clean.str.split().str[:MAX_LENGTH].str.join(" ")

    tfidf = TfidfVectorizer(max_features=VOCAB_SIZE, sublinear_tf=True)
    simple = LogisticRegression(max_iter=1000).fit(tfidf.fit_transform(opening(train)), train.label)
    baseline = score(test.label, simple.predict_proba(tfidf.transform(opening(test)))[:, 1])
    print("baseline", baseline, flush=True)

    tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
    tokenizer.fit_on_texts(train.clean)  # training articles only
    x_train, x_valid, x_test = (to_model_input(tokenizer, f.text, MAX_LENGTH) for f in (train, valid, test))

    model = build_model()
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    history = model.fit(
        x_train, train.label.values, validation_data=(x_valid, valid.label.values),
        epochs=6, batch_size=128, verbose=2,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=1, restore_best_weights=True)],
    )
    result = {
        "articles": {"train": len(train), "validation": len(valid), "test": len(test)},
        "epochs_run": len(history.history["loss"]),
        "test": score(test.label, model.predict(x_test, verbose=0, batch_size=256)[:, 0]),
        "baseline_tfidf_logistic_regression": baseline,
    }
    print(json.dumps(result, indent=2))

    here = os.path.join(BACKEND, "model")
    model.save(os.path.join(here, "model.h5"))
    with open(os.path.join(here, "tokenizer.pkl"), "wb") as f:
        pickle.dump(tokenizer, f)
    with open(os.path.join(here, "metrics.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
