import csv
import json
import random
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (
    LSTM,
    Bidirectional,
    Dense,
    Dropout,
    Embedding,
    Input,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer


SEED = 42
VOCAB_SIZE = 5000
MAX_LENGTH = 318
ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT_DIR = Path(__file__).resolve().parent
DATA_FILES = [
    ROOT / "dataset.csv",
    ROOT / "banglish_dataset.csv",
]


def normalize_text(text):
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = "".join(
        " " if unicodedata.category(char).startswith("P") else char
        for char in text
    )
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_clean_groups():
    groups = {}
    conflicting = set()

    for source_path in DATA_FILES:
        frame = pd.read_csv(source_path, encoding="utf-8")
        for raw_text, label in zip(frame["text"].astype(str), frame["isSpam"]):
            normalized = normalize_text(raw_text)
            if not normalized:
                continue
            if normalized not in groups:
                groups[normalized] = {
                    "normalized": normalized,
                    "raw": raw_text,
                    "labels": set(),
                    "sources": set(),
                }
            group = groups[normalized]
            group["labels"].add(int(label))
            group["sources"].add(source_path.name)

    for normalized, group in list(groups.items()):
        if len(group["labels"]) != 1:
            conflicting.add(normalized)
            del groups[normalized]

    rows = []
    for normalized, group in groups.items():
        for source in group["sources"]:
            rows.append(
                {
                    "normalized": normalized,
                    "text": group["raw"],
                    "label": next(iter(group["labels"])),
                    "source": source,
                    "group": normalized,
                }
            )
    return pd.DataFrame(rows), len(conflicting)


def make_fixed_group_split(frame):
    group_frame = (
        frame[["group", "label", "source"]]
        .drop_duplicates("group")
        .sort_values("group")
        .reset_index(drop=True)
    )
    group_frame["stratum"] = (
        group_frame["source"].astype(str)
        + "|"
        + group_frame["label"].astype(str)
    )

    first_split = StratifiedShuffleSplit(
        n_splits=1,
        train_size=0.70,
        random_state=SEED,
    )
    train_index, temp_index = next(
        first_split.split(
            group_frame,
            group_frame["stratum"],
        )
    )
    train_groups = set(group_frame.iloc[train_index]["group"])
    temp_groups = group_frame.iloc[temp_index].copy().reset_index(drop=True)

    second_split = StratifiedShuffleSplit(
        n_splits=1,
        train_size=0.50,
        random_state=SEED,
    )
    validation_index, test_index = next(
        second_split.split(
            temp_groups,
            temp_groups["stratum"],
        )
    )
    validation_groups = set(temp_groups.iloc[validation_index]["group"])
    test_groups = set(temp_groups.iloc[test_index]["group"])

    if train_groups & validation_groups:
        raise RuntimeError("Train and validation text groups overlap.")
    if train_groups & test_groups:
        raise RuntimeError("Train and test text groups overlap.")
    if validation_groups & test_groups:
        raise RuntimeError("Validation and test text groups overlap.")

    frame = frame.copy()
    frame["split"] = frame["group"].map(
        lambda group: (
            "train"
            if group in train_groups
            else "validation"
            if group in validation_groups
            else "test"
        )
    )
    return frame


def metric_row(name, split_name, y_true, y_pred, source=None):
    labels = [0, 1]
    precision = precision_score(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    recall = recall_score(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    f1 = f1_score(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "model": name,
        "split": split_name,
        "source": source or "overall",
        "precision_safe": precision[0],
        "recall_safe": recall[0],
        "f1_safe": f1[0],
        "precision_scam": precision[1],
        "recall_scam": recall[1],
        "f1_scam": f1[1],
        "f1_macro": f1_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        ),
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "confusion_matrix": json.dumps(cm.tolist()),
    }


def build_bilstm(mask_zero=False):
    model = Sequential(
        [
            Input(shape=(MAX_LENGTH,)),
            Embedding(
                input_dim=VOCAB_SIZE,
                output_dim=32,
                mask_zero=mask_zero,
            ),
            Bidirectional(LSTM(32)),
            Dropout(0.4),
            Dense(16, activation="relu"),
            Dropout(0.3),
            Dense(1, activation="sigmoid"),
        ],
        name="bilstm",
    )
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def sequence_arrays(texts, tokenizer):
    sequences = tokenizer.texts_to_sequences(texts)
    return pad_sequences(
        sequences,
        maxlen=MAX_LENGTH,
        padding="post",
        truncating="post",
    )


def fit_bilstm(name, train_text, train_label, val_text, val_label, mask_zero):
    np.random.seed(SEED)
    random.seed(SEED)
    tf.keras.utils.set_random_seed(SEED)

    tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
    tokenizer.fit_on_texts(train_text)
    x_train = sequence_arrays(train_text, tokenizer)
    x_val = sequence_arrays(val_text, tokenizer)

    model = build_bilstm(mask_zero=mask_zero)
    if name == "A_current_bilstm":
        callback = EarlyStopping(
            monitor="loss",
            patience=3,
            restore_best_weights=True,
        )
        validation_data = None
    else:
        callback = EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        )
        validation_data = (
            x_val,
            np.asarray(val_label, dtype=np.float32),
        )

    model.fit(
        x_train,
        np.asarray(train_label, dtype=np.float32),
        validation_data=validation_data,
        epochs=200,
        batch_size=16,
        callbacks=[callback],
        verbose=0,
        shuffle=True,
    )

    return model, tokenizer


def predict_bilstm(model, tokenizer, texts):
    probabilities = model.predict(
        sequence_arrays(texts, tokenizer),
        verbose=0,
    ).reshape(-1)
    return (probabilities >= 0.5).astype(int), probabilities


def main():
    frame, conflicting_count = load_clean_groups()
    frame = make_fixed_group_split(frame)

    if frame["group"].duplicated().any():
        raise RuntimeError("The split contains duplicate normalized text groups.")
    split_groups = {
        split: set(frame.loc[frame["split"].eq(split), "group"])
        for split in ("train", "validation", "test")
    }
    if set.intersection(*split_groups.values()):
        raise RuntimeError("Text groups overlap between splits.")

    train = frame.loc[frame["split"].eq("train")].copy()
    validation = frame.loc[frame["split"].eq("validation")].copy()
    test = frame.loc[frame["split"].eq("test")].copy()

    print(
        f"Rows after normalization/deduplication: {len(frame)} "
        f"(conflicting-label groups excluded: {conflicting_count})"
    )
    print(
        "Split rows:",
        {split: int((frame["split"] == split).sum()) for split in
         ("train", "validation", "test")},
    )
    print(
        "Split labels:",
        {
            split: frame.loc[frame["split"].eq(split), "label"].value_counts().to_dict()
            for split in ("train", "validation", "test")
        },
    )

    predictions = {}
    probabilities = {}
    metrics = []

    a_model, a_tokenizer = fit_bilstm(
        "A_current_bilstm",
        train["text"].tolist(),
        train["label"].tolist(),
        validation["text"].tolist(),
        validation["label"].tolist(),
        mask_zero=False,
    )
    for split_name, split_frame in (
        ("validation", validation),
        ("test", test),
    ):
        pred, prob = predict_bilstm(
            a_model,
            a_tokenizer,
            split_frame["text"].tolist(),
        )
        predictions[f"A_current_bilstm_{split_name}"] = pred
        probabilities[f"A_current_bilstm_{split_name}"] = prob

    b_model, b_tokenizer = fit_bilstm(
        "B_normalized_masked_bilstm",
        train["normalized"].tolist(),
        train["label"].tolist(),
        validation["normalized"].tolist(),
        validation["label"].tolist(),
        mask_zero=True,
    )
    for split_name, split_frame in (
        ("validation", validation),
        ("test", test),
    ):
        pred, prob = predict_bilstm(
            b_model,
            b_tokenizer,
            split_frame["normalized"].tolist(),
        )
        predictions[f"B_normalized_masked_bilstm_{split_name}"] = pred
        probabilities[f"B_normalized_masked_bilstm_{split_name}"] = prob

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        sublinear_tf=True,
    )
    x_train = vectorizer.fit_transform(train["normalized"])
    x_validation = vectorizer.transform(validation["normalized"])
    x_test = vectorizer.transform(test["normalized"])
    char_lr = LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=SEED,
    )
    char_lr.fit(x_train, train["label"])
    predictions["C_char_tfidf_lr_validation"] = char_lr.predict(x_validation)
    probabilities["C_char_tfidf_lr_validation"] = char_lr.predict_proba(
        x_validation
    )[:, 1]
    predictions["C_char_tfidf_lr_test"] = char_lr.predict(x_test)
    probabilities["C_char_tfidf_lr_test"] = char_lr.predict_proba(x_test)[:, 1]

    model_names = (
        "A_current_bilstm",
        "B_normalized_masked_bilstm",
        "C_char_tfidf_lr",
    )
    for model_name in model_names:
        for split_name, split_frame in (
            ("validation", validation),
            ("test", test),
        ):
            pred = predictions[f"{model_name}_{split_name}"]
            metrics.append(
                metric_row(
                    model_name,
                    split_name,
                    split_frame["label"].to_numpy(),
                    pred,
                )
            )
            for source in sorted(split_frame["source"].unique()):
                source_mask = split_frame["source"].eq(source).to_numpy()
                metrics.append(
                    metric_row(
                        model_name,
                        split_name,
                        split_frame["label"].to_numpy()[source_mask],
                        pred[source_mask],
                        source,
                    )
                )

    metrics_frame = pd.DataFrame(metrics)
    metrics_frame.to_csv(
        EXPERIMENT_DIR / "metrics.csv",
        index=False,
        encoding="utf-8",
    )

    validation_metrics = metrics_frame[
        metrics_frame["split"].eq("validation")
    ].loc[
        lambda frame: frame["source"].eq("overall")
    ].copy()
    validation_metrics = validation_metrics.sort_values(
        ["recall_scam", "f1_scam", "f1_macro"],
        ascending=False,
    )
    winner = validation_metrics.iloc[0]["model"]

    test_metrics = metrics_frame[
        metrics_frame["split"].eq("test")
        & metrics_frame["source"].eq("overall")
    ].loc[
        lambda frame: frame["model"].eq(winner)
    ].iloc[0]

    print("\nValidation ranking (scam recall first):")
    print(
        validation_metrics[
            [
                "model",
                "precision_scam",
                "recall_scam",
                "f1_scam",
                "f1_macro",
                "confusion_matrix",
            ]
        ].to_string(index=False)
    )
    print(f"\nValidation winner: {winner}")
    print(
        "Winner test result:",
        test_metrics[
            [
                "precision_scam",
                "recall_scam",
                "f1_scam",
                "f1_macro",
                "confusion_matrix",
            ]
        ].to_dict(),
    )

    pred = predictions[f"{winner}_test"]
    prob = probabilities[f"{winner}_test"]
    wrong = test.copy()
    wrong["predicted_label"] = pred
    wrong["scam_probability"] = prob
    wrong = wrong.loc[wrong["label"].to_numpy() != pred]
    wrong = wrong[
        ["text", "normalized", "label", "predicted_label",
         "scam_probability", "source", "group"]
    ]
    wrong.to_csv(
        EXPERIMENT_DIR / "errors.csv",
        index=False,
        encoding="utf-8",
    )

    with open(EXPERIMENT_DIR / "results.json", "w", encoding="utf-8") as output:
        json.dump(
            {
                "seed": SEED,
                "clean_rows": len(frame),
                "excluded_conflicting_groups": conflicting_count,
                "split_rows": {
                    split: int((frame["split"] == split).sum())
                    for split in ("train", "validation", "test")
                },
                "winner": winner,
                "winner_selection": "highest scam recall, then scam F1, then macro F1",
                "test": test_metrics.to_dict(),
            },
            output,
            ensure_ascii=False,
            indent=2,
        )


if __name__ == "__main__":
    main()
