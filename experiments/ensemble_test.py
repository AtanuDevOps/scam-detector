import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import load
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import tokenizer_from_json

import evaluate
from challenge_test import (
    A_MODEL_PATH,
    A_TOKENIZER_PATH,
    C_MODEL_PATH,
    C_VECTORIZER_PATH,
    CHALLENGE_PATH,
)


SEED = 42
EXPERIMENT_DIR = Path(__file__).resolve().parent


def load_tokenizer(path):
    with open(path, encoding="utf-8") as source:
        return tokenizer_from_json(source.read())


def probability_a(model, tokenizer, texts):
    padded = evaluate.sequence_arrays(texts, tokenizer)
    return model.predict(padded, verbose=0).reshape(-1)


def probability_c(model, vectorizer, texts):
    normalized = [evaluate.normalize_text(text) for text in texts]
    matrix = vectorizer.transform(normalized)
    return model.predict_proba(matrix)[:, 1]


def metrics_row(model_name, language, y_true, y_pred):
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
        "scams_caught": int(np.sum((np.asarray(y_true) == 1) & (np.asarray(y_pred) == 1))),
        "scams_total": int(np.sum(np.asarray(y_true) == 1)),
        "safe_wrongly_flagged": int(np.sum((np.asarray(y_true) == 0) & (np.asarray(y_pred) == 1))),
        "safe_total": int(np.sum(np.asarray(y_true) == 0)),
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
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        ).tolist(),
    }


def main():
    frame, conflicting_count = evaluate.load_clean_groups()
    frame = evaluate.make_fixed_group_split(frame)
    validation = frame.loc[frame["split"].eq("validation")].copy()

    model_a = load_model(A_MODEL_PATH)
    tokenizer_a = load_tokenizer(A_TOKENIZER_PATH)
    model_c = load(C_MODEL_PATH)
    vectorizer_c = load(C_VECTORIZER_PATH)

    val_text = validation["text"].astype(str).tolist()
    val_prob_a = probability_a(model_a, tokenizer_a, val_text)
    val_prob_c = probability_c(model_c, vectorizer_c, val_text)
    val_labels = validation["label"].to_numpy(dtype=int)

    best = None
    weight = 0.0
    while weight <= 1.00001:
        ensemble_prob = weight * val_prob_a + (1.0 - weight) * val_prob_c
        threshold = 0.05
        while threshold <= 0.95001:
            predictions = (ensemble_prob >= threshold).astype(int)
            recall_scam = recall_score(
                val_labels,
                predictions,
                pos_label=1,
                zero_division=0,
            )
            precision_scam = precision_score(
                val_labels,
                predictions,
                pos_label=1,
                zero_division=0,
            )
            f1_scam = f1_score(
                val_labels,
                predictions,
                pos_label=1,
                zero_division=0,
            )
            f1_macro = f1_score(
                val_labels,
                predictions,
                labels=[0, 1],
                average="macro",
                zero_division=0,
            )
            candidate = (
                f1_scam,
                recall_scam,
                f1_macro,
                -threshold,
                -abs(weight - 0.5),
            )
            if best is None or candidate > best["candidate"]:
                best = {
                    "candidate": candidate,
                    "weight_a": round(weight, 2),
                        "weight_c": round(1.0 - weight, 2),
                    "threshold": round(threshold, 2),
                    "probability": ensemble_prob,
                    "f1_scam": f1_scam,
                    "recall_scam": recall_scam,
                    "precision_scam": precision_scam,
                    "f1_macro": f1_macro,
                }
            threshold += 0.01
        weight += 0.05

    challenge = pd.read_csv(CHALLENGE_PATH, encoding="utf-8")
    if len(challenge) != 60:
        raise RuntimeError("challenge.csv must contain 60 rows")
    challenge_text = challenge["text"].astype(str).tolist()
    challenge_prob_a = probability_a(model_a, tokenizer_a, challenge_text)
    challenge_prob_c = probability_c(model_c, vectorizer_c, challenge_text)
    challenge_prob = (
        best["weight_a"] * challenge_prob_a
        + (1.0 - best["weight_a"]) * challenge_prob_c
    )
    challenge_pred = (challenge_prob >= best["threshold"]).astype(int)

    challenge["predicted_label"] = challenge_pred
    challenge["ensemble_probability_scam"] = challenge_prob

    rows = []
    mistakes = challenge[
        challenge["label"].to_numpy() != challenge["predicted_label"].to_numpy()
    ].copy()

    for language in ("English", "Bangla", "Banglish"):
        language_frame = challenge[challenge["language"].eq(language)]
        rows.append(
            metrics_row(
                "A_plus_C_ensemble",
                language,
                language_frame["label"].to_numpy(),
                language_frame["predicted_label"].to_numpy(),
            )
        )

    pd.DataFrame(rows).to_csv(
        EXPERIMENT_DIR / "ensemble_challenge_metrics.csv",
        index=False,
        encoding="utf-8",
    )
    mistakes[
        [
            "text",
            "label",
            "language",
            "predicted_label",
            "ensemble_probability_scam",
        ]
    ].to_csv(
        EXPERIMENT_DIR / "ensemble_challenge_errors.csv",
        index=False,
        encoding="utf-8",
    )

    result = {
        "seed": SEED,
        "selection_source": "validation_only",
        "selection_metric": "maximum scam F1, ties favor scam recall then macro F1",
        "weight_a": best["weight_a"],
        "weight_c": round(1.0 - best["weight_a"], 2),
        "threshold": best["threshold"],
        "validation": {
            "precision_scam": best["precision_scam"],
            "recall_scam": best["recall_scam"],
            "f1_scam": best["f1_scam"],
            "f1_macro": best["f1_macro"],
        },
        "challenge_rows": len(challenge),
        "challenge": rows,
        "challenge_mistake_count": len(mistakes),
    }
    with open(
        EXPERIMENT_DIR / "ensemble_results.json",
        "w",
        encoding="utf-8",
    ) as output:
        json.dump(result, output, ensure_ascii=False, indent=2)

    print(
        "Validation-selected ensemble:",
        f"weight_A={best['weight_a']}",
        f"weight_C={best['weight_c']}",
        f"threshold={best['threshold']}",
    )
    print(
        "Validation scam metrics:",
        f"precision={best['precision_scam']:.4f}",
        f"recall={best['recall_scam']:.4f}",
        f"F1={best['f1_scam']:.4f}",
    )
    print("\nChallenge per-language results:")
    print(
        pd.DataFrame(rows)[
            [
                "language",
                "scams_caught",
                "scams_total",
                "safe_wrongly_flagged",
                "safe_total",
                "precision_scam",
                "recall_scam",
                "f1_scam",
                "confusion_matrix",
            ]
        ].to_string(index=False)
    )
    print(f"\nChallenge mistakes: {len(mistakes)}")


if __name__ == "__main__":
    main()
