import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import tokenizer_from_json

import evaluate


SEED = 42
EXPERIMENT_DIR = Path(__file__).resolve().parent
CHALLENGE_PATH = EXPERIMENT_DIR / "challenge.csv"
A_MODEL_PATH = EXPERIMENT_DIR / "A_current_bilstm.keras"
A_TOKENIZER_PATH = EXPERIMENT_DIR / "A_current_bilstm_tokenizer.json"
B_MODEL_PATH = EXPERIMENT_DIR / "B_normalized_masked_bilstm.keras"
B_TOKENIZER_PATH = EXPERIMENT_DIR / "B_normalized_masked_bilstm_tokenizer.json"
C_VECTORIZER_PATH = EXPERIMENT_DIR / "C_char_tfidf.joblib"
C_MODEL_PATH = EXPERIMENT_DIR / "C_logistic_regression.joblib"


def save_tokenizer(tokenizer, path):
    with open(path, "w", encoding="utf-8") as output:
        output.write(tokenizer.to_json())


def load_tokenizer(path):
    with open(path, encoding="utf-8") as source:
        return tokenizer_from_json(source.read())


def get_training_split():
    frame, conflicting_count = evaluate.load_clean_groups()
    frame = evaluate.make_fixed_group_split(frame)
    train = frame.loc[frame["split"].eq("train")].copy()
    validation = frame.loc[frame["split"].eq("validation")].copy()
    return train, validation


def train_model_a(train, validation):
    model, tokenizer = evaluate.fit_bilstm(
        "A_current_bilstm",
        train["text"].tolist(),
        train["label"].tolist(),
        validation["text"].tolist(),
        validation["label"].tolist(),
        mask_zero=False,
    )
    model.save(A_MODEL_PATH)
    save_tokenizer(tokenizer, A_TOKENIZER_PATH)
    return model, tokenizer


def train_model_b(train, validation):
    model, tokenizer = evaluate.fit_bilstm(
        "B_normalized_masked_bilstm",
        train["normalized"].tolist(),
        train["label"].tolist(),
        validation["normalized"].tolist(),
        validation["label"].tolist(),
        mask_zero=True,
    )
    model.save(B_MODEL_PATH)
    save_tokenizer(tokenizer, B_TOKENIZER_PATH)
    return model, tokenizer


def train_model_c(train):
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        sublinear_tf=True,
    )
    x_train = vectorizer.fit_transform(train["normalized"])
    model = LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=SEED,
    )
    model.fit(x_train, train["label"])
    dump(vectorizer, C_VECTORIZER_PATH)
    dump(model, C_MODEL_PATH)
    return model, vectorizer


def predict_model_c(model, vectorizer, texts):
    normalized = [evaluate.normalize_text(text) for text in texts]
    matrix = vectorizer.transform(normalized)
    probabilities = model.predict_proba(matrix)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    return predictions, probabilities


def predict(model, tokenizer, texts, normalized=False):
    prepared = (
        [evaluate.normalize_text(text) for text in texts]
        if normalized
        else texts
    )
    probabilities = evaluate.sequence_arrays(prepared, tokenizer)
    probabilities = model.predict(probabilities, verbose=0).reshape(-1)
    predictions = (probabilities >= 0.5).astype(int)
    return predictions, probabilities


def language_metrics(model_name, language, y_true, y_pred):
    precision = precision_score(
        y_true,
        y_pred,
        labels=[0, 1],
        average=None,
        zero_division=0,
    )
    recall = recall_score(
        y_true,
        y_pred,
        labels=[0, 1],
        average=None,
        zero_division=0,
    )
    f1 = f1_score(
        y_true,
        y_pred,
        labels=[0, 1],
        average=None,
        zero_division=0,
    )
    return {
        "model": model_name,
        "language": language,
        "precision_safe": precision[0],
        "recall_safe": recall[0],
        "f1_safe": f1[0],
        "precision_scam": precision[1],
        "recall_scam": recall[1],
        "f1_scam": f1[1],
        "f1_macro": f1_score(
            y_true,
            y_pred,
            labels=[0, 1],
            average="macro",
            zero_division=0,
        ),
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "confusion_matrix": json.dumps(
            confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
        ),
    }


def infer_language(text):
    has_bangla = any("\u0980" <= char <= "\u09ff" for char in text)
    has_latin = any(char.isascii() and char.isalpha() for char in text)
    if has_bangla and has_latin:
        return "Banglish"
    if has_bangla:
        return "Bangla"
    return "English"


def export_review_csv(model_c, vectorizer_c, train_frame):
    grouped = {}

    for source_path in evaluate.DATA_FILES:
        frame = pd.read_csv(source_path, encoding="utf-8")
        for raw_text, label in zip(frame["text"].astype(str), frame["isSpam"]):
            normalized = evaluate.normalize_text(raw_text)
            if not normalized:
                continue
            grouped.setdefault(
                normalized,
                {
                    "labels": set(),
                    "rows": [],
                    "sources": set(),
                },
            )
            grouped[normalized]["labels"].add(int(label))
            grouped[normalized]["sources"].add(source_path.name)
            grouped[normalized]["rows"].append(
                (str(raw_text), int(label), source_path.name)
            )

    review_rows = []
    for normalized, group in grouped.items():
        if len(group["labels"]) > 1:
            for raw_text, label, source in group["rows"]:
                review_rows.append(
                    {
                        "text": raw_text,
                        "label": label,
                        "language": infer_language(raw_text),
                        "normalized": normalized,
                        "source": source,
                        "reason": "conflicting_label",
                        "model_probability_scam": "",
                        "correct_label": "",
                    }
                )

    train_matrix = vectorizer_c.transform(train_frame["normalized"])
    train_probabilities = model_c.predict_proba(train_matrix)[:, 1]
    for row, probability in zip(
        train_frame.to_dict("records"),
        train_probabilities,
    ):
        label = int(row["label"])
        strongly_disagrees = (
            label == 1 and probability < 0.10
        ) or (
            label == 0 and probability > 0.90
        )
        if strongly_disagrees:
            review_rows.append(
                {
                    "text": row["text"],
                    "label": label,
                    "language": infer_language(str(row["text"])),
                    "normalized": row["normalized"],
                    "source": row["source"],
                    "reason": "strong_model_disagreement",
                    "model_probability_scam": float(probability),
                    "correct_label": "",
                }
            )

    review = pd.DataFrame(
        review_rows,
        columns=[
            "text",
            "label",
            "language",
            "normalized",
            "source",
            "reason",
            "model_probability_scam",
            "correct_label",
        ],
    )
    review = review.drop_duplicates(
        subset=["text", "label", "source", "reason"]
    )
    review.to_csv(
        EXPERIMENT_DIR / "review.csv",
        index=False,
        encoding="utf-8",
    )
    return review


def main():
    challenge = pd.read_csv(CHALLENGE_PATH, encoding="utf-8")
    if len(challenge) != 60:
        raise RuntimeError(f"challenge.csv must contain 60 rows; found {len(challenge)}")
    if set(challenge.columns) != {"text", "label", "language"}:
        raise RuntimeError("challenge.csv columns must be text,label,language")
    if challenge["label"].value_counts().to_dict() != {0: 30, 1: 30}:
        raise RuntimeError("challenge.csv must contain 30 safe and 30 scam rows")
    if challenge["language"].value_counts().to_dict() != {
        "English": 20,
        "Bangla": 20,
        "Banglish": 20,
    }:
        raise RuntimeError(
            "challenge.csv must contain 20 rows in English, Bangla and Banglish"
        )

    train, validation = get_training_split()

    challenge_normalized = {
        evaluate.normalize_text(text)
        for text in challenge["text"].astype(str)
    }
    training_normalized = set(train["normalized"]) | set(validation["normalized"])
    leaked_challenge_text = challenge_normalized & training_normalized
    if leaked_challenge_text:
        raise RuntimeError(
            "Challenge text overlaps the existing training/validation split."
        )

    if A_MODEL_PATH.exists() and A_TOKENIZER_PATH.exists():
        model_a = load_model(A_MODEL_PATH)
        tokenizer_a = load_tokenizer(A_TOKENIZER_PATH)
    else:
        model_a, tokenizer_a = train_model_a(train, validation)

    if B_MODEL_PATH.exists() and B_TOKENIZER_PATH.exists():
        model_b = load_model(B_MODEL_PATH)
        tokenizer_b = load_tokenizer(B_TOKENIZER_PATH)
    else:
        model_b, tokenizer_b = train_model_b(train, validation)

    if C_VECTORIZER_PATH.exists() and C_MODEL_PATH.exists():
        vectorizer_c = load(C_VECTORIZER_PATH)
        model_c = load(C_MODEL_PATH)
    else:
        model_c, vectorizer_c = train_model_c(train)

    export_review_csv(model_c, vectorizer_c, train)

    challenge_text = challenge["text"].astype(str).tolist()
    pred_a, prob_a = predict(model_a, tokenizer_a, challenge_text)
    pred_b, prob_b = predict(
        model_b,
        tokenizer_b,
        challenge_text,
        normalized=True,
    )
    pred_c, prob_c = predict_model_c(model_c, vectorizer_c, challenge_text)

    model_outputs = {
        "A_current_bilstm": (pred_a, prob_a),
        "B_normalized_masked_bilstm": (pred_b, prob_b),
        "C_char_tfidf_lr": (pred_c, prob_c),
    }
    all_metrics = []
    all_mistakes = []

    for model_name, (predictions, probabilities) in model_outputs.items():
        challenge_copy = challenge.copy()
        challenge_copy["predicted_label"] = predictions
        challenge_copy["scam_probability"] = probabilities

        for language in ("English", "Bangla", "Banglish"):
            language_frame = challenge_copy[
                challenge_copy["language"].eq(language)
            ]
            all_metrics.append(
                language_metrics(
                    model_name,
                    language,
                    language_frame["label"].to_numpy(),
                    language_frame["predicted_label"].to_numpy(),
                )
            )

        mistakes = challenge_copy[
            challenge_copy["label"].to_numpy()
            != challenge_copy["predicted_label"].to_numpy()
        ].copy()
        mistakes.insert(0, "model", model_name)
        all_mistakes.append(mistakes)

    pd.DataFrame(all_metrics).to_csv(
        EXPERIMENT_DIR / "challenge_metrics.csv",
        index=False,
        encoding="utf-8",
    )
    pd.concat(all_mistakes, ignore_index=True).to_csv(
        EXPERIMENT_DIR / "challenge_errors.csv",
        index=False,
        encoding="utf-8",
    )

    print(
        "Challenge rows:",
        challenge["language"].value_counts().to_dict(),
        challenge["label"].value_counts().to_dict(),
    )
    print("\nPer-language metrics:")
    print(
        pd.DataFrame(all_metrics)[
            [
                "model",
                "language",
                "precision_safe",
                "recall_safe",
                "f1_safe",
                "precision_scam",
                "recall_scam",
                "f1_scam",
                "f1_macro",
                "confusion_matrix",
            ]
        ].to_string(index=False)
    )

    print("\nEvery mistake:")
    mistakes_frame = pd.concat(all_mistakes, ignore_index=True)
    if mistakes_frame.empty:
        print("None")
    else:
        printable_mistakes = mistakes_frame[
            [
                "model",
                "text",
                "label",
                "predicted_label",
                "scam_probability",
                "language",
            ]
        ].copy()
        printable_mistakes["text"] = printable_mistakes["text"].map(
            lambda text: str(text).encode("ascii", "backslashreplace").decode("ascii")
        )
        print(printable_mistakes.to_string(index=False))

    results = {
        "seed": SEED,
        "challenge_rows": len(challenge),
        "challenge_label_balance": challenge["label"].value_counts().to_dict(),
        "challenge_language_balance": challenge["language"].value_counts().to_dict(),
        "metrics": all_metrics,
        "mistake_count": {
            model_name: int(len(mistakes))
            for model_name, mistakes in zip(
                model_outputs,
                all_mistakes,
            )
        },
    }
    with open(
        EXPERIMENT_DIR / "challenge_results.json",
        "w",
        encoding="utf-8",
    ) as output:
        json.dump(results, output, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
