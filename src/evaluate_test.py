"""Final evaluation of CharCNN and TF-IDF + LinearSVC on the held-out test set."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    ConfusionMatrixDisplay,
)


# The script is intended to be launched from the project root:
# python .\src\evaluate_test.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
TEST_PATH = DATA_DIR / "test.csv"
CHARCNN_PATH = MODELS_DIR / "charcnn_best.pt"
BASELINE_PATH = MODELS_DIR / "tfidf_svm.joblib"

BATCH_SIZE = 64
DEVICE = torch.device("cpu")


# Import the exact CharCNN architecture used during training.
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from model import CharCNN
except ImportError:
    # Fallback for environments where the project root is on sys.path.
    from src.model import CharCNN


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def encode_text(text: str, char_to_idx: dict[str, int], max_length: int) -> list[int]:
    """Convert text to character IDs, then truncate/pad to max_length."""
    pad_idx = char_to_idx.get("<PAD>", 0)
    unk_idx = char_to_idx.get("<UNK>", 1)
    text = str(text)
    encoded = [char_to_idx.get(char, unk_idx) for char in text[:max_length]]
    if len(encoded) < max_length:
        encoded.extend([pad_idx] * (max_length - len(encoded)))
    return encoded


def build_charcnn(checkpoint: dict[str, Any]) -> torch.nn.Module:
    """Instantiate CharCNN using dimensions saved in its checkpoint."""
    model = CharCNN(
        vocab_size=int(checkpoint["vocab_size"]),
        num_classes=int(checkpoint["num_classes"]),
        embedding_dim=int(checkpoint["embedding_dim"]),
    )

    state_dict = checkpoint["model_state_dict"]
    # Support checkpoints saved from DataParallel, if that was ever used.
    if state_dict and all(key.startswith("module.") for key in state_dict):
        state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


def predict_charcnn(
    model: torch.nn.Module,
    texts: list[str],
    char_to_idx: dict[str, int],
    max_length: int,
) -> np.ndarray:
    encoded = np.asarray(
        [encode_text(text, char_to_idx, max_length) for text in texts],
        dtype=np.int64,
    )

    probability_batches: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(encoded), BATCH_SIZE):
            batch = torch.tensor(encoded[start : start + BATCH_SIZE], dtype=torch.long, device=DEVICE)
            logits = model(batch)
            # Most classifiers return logits directly. This also handles a model
            # that returns (logits, auxiliary_output).
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            probabilities = torch.softmax(logits, dim=1)
            probability_batches.append(probabilities.cpu().numpy())

    return np.concatenate(probability_batches, axis=0)


def label_to_index(value: Any, label_to_idx: dict[str, int], classes: list[str]) -> int:
    """Map either author-name labels or integer-encoded labels to class indices."""
    if isinstance(value, (int, np.integer)):
        index = int(value)
        if 0 <= index < len(classes):
            return index

    text_value = str(value)
    if text_value in label_to_idx:
        return int(label_to_idx[text_value])
    if text_value in classes:
        return classes.index(text_value)

    raise ValueError(
        f"Не удалось сопоставить метку {value!r} с классами модели. "
        f"Доступные классы: {classes}"
    )


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict[str, Any]:
    labels = list(range(len(classes)))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def save_report_csv(metrics: dict[str, Any], path: Path) -> None:
    pd.DataFrame(metrics["classification_report"]).transpose().to_csv(
        path,
        encoding="utf-8-sig",
        index=True,
    )


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str], path: Path, title: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    fig, ax = plt.subplots(figsize=(10, 8))
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    display.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False, xticks_rotation=35)
    ax.set_title(title)
    ax.set_xlabel("Предсказанный автор")
    ax.set_ylabel("Истинный автор")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def print_metrics(title: str, y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict[str, Any]:
    metrics = calculate_metrics(y_true, y_pred, classes)
    print(f"\n=== {title} ===")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(classes))),
            target_names=classes,
            zero_division=0,
        )
    )
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Macro-F1:  {metrics['macro_f1']:.4f}")
    return metrics


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    for path in (TEST_PATH, CHARCNN_PATH, BASELINE_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Не найден необходимый файл: {path}")

    print("[1/6] Загружаем тестовую выборку...")
    test_df = pd.read_csv(TEST_PATH).reset_index(drop=True)
    required_columns = {"text", "author", "work_id", "title"}
    missing_columns = required_columns - set(test_df.columns)
    if missing_columns:
        raise ValueError(f"В test.csv отсутствуют столбцы: {sorted(missing_columns)}")
    if test_df.empty:
        raise ValueError("Тестовая выборка пуста.")

    texts = test_df["text"].fillna("").astype(str).tolist()
    print(f"Тестовых фрагментов: {len(test_df)}")
    print(f"Произведений: {test_df['work_id'].nunique()}")
    print("Распределение фрагментов по авторам:")
    print(test_df["author"].value_counts().to_string())

    print("\n[2/6] Загружаем контрольную точку CharCNN...")
    checkpoint = torch.load(CHARCNN_PATH, map_location=DEVICE, weights_only=False)
    classes = list(checkpoint["classes"])
    label_to_idx = {str(key): int(value) for key, value in checkpoint["label_to_idx"].items()}
    char_to_idx = checkpoint["char_to_idx"]
    max_length = int(checkpoint["max_length"])

    if len(classes) != int(checkpoint["num_classes"]):
        raise ValueError("Число классов в checkpoint не совпадает с num_classes.")
    if len(char_to_idx) != int(checkpoint["vocab_size"]):
        raise ValueError(
            "Размер char_to_idx не совпадает с vocab_size в checkpoint: "
            f"{len(char_to_idx)} против {checkpoint['vocab_size']}."
        )

    unknown_authors = sorted(set(test_df["author"].astype(str)) - set(classes))
    if unknown_authors:
        raise ValueError(f"В тестовой выборке есть неизвестные авторы: {unknown_authors}")

    y_true = np.asarray([label_to_idx[str(author)] for author in test_df["author"]], dtype=np.int64)

    model = build_charcnn(checkpoint)
    print(f"CharCNN: best_epoch={checkpoint.get('best_epoch')}, "
          f"validation_macro_f1={checkpoint.get('val_macro_f1')}")

    print("\n[3/6] Получаем предсказания CharCNN...")
    cnn_probabilities = predict_charcnn(model, texts, char_to_idx, max_length)
    if cnn_probabilities.shape != (len(test_df), len(classes)):
        raise ValueError(f"Неожиданный размер выходов CharCNN: {cnn_probabilities.shape}")
    cnn_pred = np.argmax(cnn_probabilities, axis=1)
    cnn_confidence = np.max(cnn_probabilities, axis=1)

    print("\n[4/6] Получаем предсказания TF-IDF + LinearSVC...")
    baseline = joblib.load(BASELINE_PATH)
    vectorizer = baseline["vectorizer"]
    classifier = baseline["classifier"]
    features = vectorizer.transform(texts)
    svm_raw_pred = classifier.predict(features)
    svm_pred = np.asarray(
        [label_to_index(value, label_to_idx, classes) for value in svm_raw_pred],
        dtype=np.int64,
    )

    # LinearSVC decision scores are not probabilities. They are used only for
    # ranking classes and averaging evidence across fragments of one work.
    svm_raw_scores = classifier.decision_function(features)
    svm_classes = list(classifier.classes_)
    if np.ndim(svm_raw_scores) != 2 or svm_raw_scores.shape[1] != len(svm_classes):
        raise ValueError(
            "Неожиданный формат decision_function у LinearSVC: "
            f"shape={np.shape(svm_raw_scores)}, classes={svm_classes}"
        )

    svm_scores = np.full((len(test_df), len(classes)), -np.inf, dtype=np.float64)
    for score_column, class_value in enumerate(svm_classes):
        class_index = label_to_index(class_value, label_to_idx, classes)
        svm_scores[:, class_index] = svm_raw_scores[:, score_column]
    if not np.isfinite(svm_scores).all():
        raise ValueError("Не удалось корректно сопоставить все столбцы оценок LinearSVC с классами.")

    print("\n[5/6] Рассчитываем метрики по фрагментам...")
    cnn_fragment_metrics = print_metrics("CharCNN — тестовая выборка, фрагменты", y_true, cnn_pred, classes)
    svm_fragment_metrics = print_metrics("TF-IDF + LinearSVC — тестовая выборка, фрагменты", y_true, svm_pred, classes)

    save_report_csv(cnn_fragment_metrics, REPORTS_DIR / "test_charcnn_report.csv")
    save_report_csv(svm_fragment_metrics, REPORTS_DIR / "test_svm_report.csv")
    save_confusion_matrix(
        y_true, cnn_pred, classes,
        REPORTS_DIR / "test_charcnn_confusion_matrix.png",
        "CharCNN: матрица ошибок (тестовая выборка, фрагменты)",
    )
    save_confusion_matrix(
        y_true, svm_pred, classes,
        REPORTS_DIR / "test_svm_confusion_matrix.png",
        "TF-IDF + LinearSVC: матрица ошибок (тестовая выборка, фрагменты)",
    )

    # Aggregate predictions by source work. Each work has one true author.
    work_rows: list[dict[str, Any]] = []
    for work_id, group in test_df.groupby("work_id", sort=False):
        positions = group.index.to_numpy(dtype=np.int64)
        true_authors = group["author"].astype(str).unique()
        if len(true_authors) != 1:
            raise ValueError(
                f"Для work_id={work_id!r} обнаружено несколько истинных авторов: {true_authors.tolist()}"
            )

        cnn_mean_prob = cnn_probabilities[positions].mean(axis=0)
        cnn_mean_prob_pred = int(np.argmax(cnn_mean_prob))
        cnn_votes = np.bincount(cnn_pred[positions], minlength=len(classes))
        cnn_majority_pred = int(np.argmax(cnn_votes))

        svm_mean_score = svm_scores[positions].mean(axis=0)
        svm_mean_score_pred = int(np.argmax(svm_mean_score))
        svm_votes = np.bincount(svm_pred[positions], minlength=len(classes))
        svm_majority_pred = int(np.argmax(svm_votes))

        work_rows.append({
            "work_id": work_id,
            "title": str(group["title"].iloc[0]),
            "author": true_authors[0],
            "fragment_count": int(len(group)),
            "charcnn_mean_probability_prediction": classes[cnn_mean_prob_pred],
            "charcnn_mean_probability_confidence": float(cnn_mean_prob[cnn_mean_prob_pred]),
            "charcnn_majority_prediction": classes[cnn_majority_pred],
            "tfidf_svm_mean_score_prediction": classes[svm_mean_score_pred],
            "tfidf_svm_majority_prediction": classes[svm_majority_pred],
        })

    work_df = pd.DataFrame(work_rows)
    y_work_true = np.asarray([label_to_idx[author] for author in work_df["author"]], dtype=np.int64)
    work_prediction_columns = {
        "charcnn_mean_probability": "charcnn_mean_probability_prediction",
        "charcnn_majority_vote": "charcnn_majority_prediction",
        "tfidf_svm_mean_decision_score": "tfidf_svm_mean_score_prediction",
        "tfidf_svm_majority_vote": "tfidf_svm_majority_prediction",
    }

    work_metrics: dict[str, Any] = {}
    for metric_name, column in work_prediction_columns.items():
        y_work_pred = np.asarray([label_to_idx[name] for name in work_df[column]], dtype=np.int64)
        work_metrics[metric_name] = print_metrics(
            f"{metric_name} — тестовая выборка, произведения",
            y_work_true,
            y_work_pred,
            classes,
        )
        safe_name = metric_name.replace(" ", "_")
        save_report_csv(work_metrics[metric_name], REPORTS_DIR / f"test_work_{safe_name}_report.csv")
        save_confusion_matrix(
            y_work_true,
            y_work_pred,
            classes,
            REPORTS_DIR / f"test_work_{safe_name}_confusion_matrix.png",
            f"{metric_name}: матрица ошибок (тестовая выборка, произведения)",
        )

    print("\n[6/6] Сохраняем результаты...")
    fragment_predictions = test_df.copy()
    fragment_predictions["charcnn_predicted_author"] = [classes[index] for index in cnn_pred]
    fragment_predictions["charcnn_confidence"] = cnn_confidence
    fragment_predictions["tfidf_svm_predicted_author"] = [classes[index] for index in svm_pred]
    fragment_predictions["tfidf_svm_max_decision_score"] = np.max(svm_scores, axis=1)
    fragment_predictions.to_csv(
        REPORTS_DIR / "test_fragment_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    work_df.to_csv(
        REPORTS_DIR / "test_work_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    metrics_payload = {
        "test_fragments": int(len(test_df)),
        "test_works": int(test_df["work_id"].nunique()),
        "classes": classes,
        "charcnn_checkpoint": {
            "best_epoch": int(checkpoint["best_epoch"]),
            "validation_accuracy": float(checkpoint["val_accuracy"]),
            "validation_macro_f1": float(checkpoint["val_macro_f1"]),
        },
        "fragment_level": {
            "charcnn": cnn_fragment_metrics,
            "tfidf_linear_svc": svm_fragment_metrics,
        },
        "work_level": work_metrics,
        "note": "LinearSVC decision scores are ranking scores, not calibrated probabilities.",
    }
    with (REPORTS_DIR / "test_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics_payload, file, ensure_ascii=False, indent=4)

    print("\n=== ТЕСТИРОВАНИЕ ЗАВЕРШЕНО ===")
    print(f"Фрагментов: {len(test_df)}")
    print(f"Произведений: {len(work_df)}")
    print(f"CharCNN fragment Macro-F1: {cnn_fragment_metrics['macro_f1']:.4f}")
    print(f"LinearSVC fragment Macro-F1: {svm_fragment_metrics['macro_f1']:.4f}")
    print(
        "CharCNN work Macro-F1 (mean probability): "
        f"{work_metrics['charcnn_mean_probability']['macro_f1']:.4f}"
    )
    print(
        "LinearSVC work Macro-F1 (mean decision score): "
        f"{work_metrics['tfidf_svm_mean_decision_score']['macro_f1']:.4f}"
    )
    print(f"\nВсе результаты сохранены в: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
