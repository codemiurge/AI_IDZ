
import csv
import json
import time

from pathlib import Path

import joblib
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

import matplotlib.pyplot as plt


# ============================================================
# ПУТИ
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


# ============================================================
# ПАРАМЕТРЫ
# ============================================================

RANDOM_SEED = 42

NGRAM_RANGE = (2, 5)
MIN_DF = 2
MAX_FEATURES = 150_000

C = 1.0


def log(message):
    print(message, flush=True)


def read_csv(path):
    with open(
        path,
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    start_time = time.time()

    # --------------------------------------------------------
    # 1. ЗАГРУЗКА ДАННЫХ
    # --------------------------------------------------------

    log("[1/5] Загружаем данные...")

    train_rows = read_csv(DATA_DIR / "train.csv")
    val_rows = read_csv(DATA_DIR / "validation.csv")

    with open(
        DATA_DIR / "classes.json",
        "r",
        encoding="utf-8",
    ) as file:
        classes = json.load(file)

    X_train = [row["text"] for row in train_rows]
    y_train = [row["author"] for row in train_rows]

    X_val = [row["text"] for row in val_rows]
    y_val = [row["author"] for row in val_rows]

    log(f"Train: {len(X_train)}")
    log(f"Validation: {len(X_val)}")

    # --------------------------------------------------------
    # 2. TF-IDF
    # --------------------------------------------------------

    log("\n[2/5] Создаём TF-IDF...")

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=NGRAM_RANGE,
        min_df=MIN_DF,
        max_features=MAX_FEATURES,
        sublinear_tf=True,
        dtype=np.float32,
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)

    log(
        f"Размерность признаков: "
        f"{X_train_tfidf.shape[1]}"
    )

    X_val_tfidf = vectorizer.transform(X_val)

    # --------------------------------------------------------
    # 3. ОБУЧЕНИЕ LINEAR SVC
    # --------------------------------------------------------

    log("\n[3/5] Обучаем LinearSVC...")

    classifier = LinearSVC(
        C=C,
        class_weight="balanced",
        max_iter=5000,
        random_state=RANDOM_SEED,
    )

    classifier.fit(X_train_tfidf, y_train)

    log("Обучение завершено.")

    # --------------------------------------------------------
    # 4. ОЦЕНКА
    # --------------------------------------------------------

    log("\n[4/5] Проверяем качество...")

    train_predictions = classifier.predict(X_train_tfidf)
    val_predictions = classifier.predict(X_val_tfidf)

    train_accuracy = accuracy_score(
        y_train,
        train_predictions,
    )

    val_accuracy = accuracy_score(
        y_val,
        val_predictions,
    )

    train_f1 = f1_score(
        y_train,
        train_predictions,
        labels=classes,
        average="macro",
        zero_division=0,
    )

    val_f1 = f1_score(
        y_val,
        val_predictions,
        labels=classes,
        average="macro",
        zero_division=0,
    )

    log("\n=== CLASSIFICATION REPORT ===")

    report = classification_report(
        y_val,
        val_predictions,
        labels=classes,
        target_names=classes,
        digits=4,
        zero_division=0,
    )

    log(report)

    log(f"Train Accuracy: {train_accuracy:.4f}")
    log(f"Validation Accuracy: {val_accuracy:.4f}")

    log(f"Train Macro-F1: {train_f1:.4f}")
    log(f"Validation Macro-F1: {val_f1:.4f}")

    # --------------------------------------------------------
    # 5. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
    # --------------------------------------------------------

    log("\n[5/5] Сохраняем результаты...")

    # Сохраняем модель и векторизатор.
    model_path = MODEL_DIR / "tfidf_svm.joblib"

    joblib.dump(
        {
            "vectorizer": vectorizer,
            "classifier": classifier,
            "classes": classes,
        },
        model_path,
    )

    # Отчёт по каждому автору.
    report_dict = classification_report(
        y_val,
        val_predictions,
        labels=classes,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )

    report_path = REPORTS_DIR / "baseline_report.csv"

    with open(
        report_path,
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        fields = [
            "author",
            "precision",
            "recall",
            "f1-score",
            "support",
        ]

        writer = csv.DictWriter(file, fieldnames=fields)

        writer.writeheader()

        for author in classes:
            writer.writerow({
                "author": author,
                **report_dict[author],
            })

    # Матрица ошибок.
    cm = confusion_matrix(
        y_val,
        val_predictions,
        labels=classes,
    )

    matrix_path = REPORTS_DIR / "baseline_confusion_matrix.png"

    fig, ax = plt.subplots(figsize=(11, 8))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=classes,
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        values_format="d",
        colorbar=False,
    )

    ax.set_title("TF-IDF + LinearSVC — Validation")

    plt.tight_layout()
    plt.savefig(matrix_path, dpi=180, bbox_inches="tight")
    plt.close()

    # Сохраняем метрики.
    metrics = {
        "model": "TF-IDF + LinearSVC",
        "train_accuracy": train_accuracy,
        "train_macro_f1": train_f1,
        "validation_accuracy": val_accuracy,
        "validation_macro_f1": val_f1,
        "ngram_range": NGRAM_RANGE,
        "max_features": MAX_FEATURES,
    }

    with open(
        REPORTS_DIR / "baseline_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metrics,
            file,
            ensure_ascii=False,
            indent=4,
        )

    # Сравниваем с предыдущим запуском CharCNN.
    charcnn_path = REPORTS_DIR / "validation_metrics.json"

    if charcnn_path.exists():
        with open(
            charcnn_path,
            "r",
            encoding="utf-8",
        ) as file:
            cnn_metrics = json.load(file)

        comparison_path = REPORTS_DIR / "model_comparison.csv"

        with open(
            comparison_path,
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "Модель",
                "Accuracy",
                "Macro-F1",
            ])

            writer.writerow([
                "CharCNN",
                cnn_metrics["accuracy"],
                cnn_metrics["macro_f1"],
            ])

            writer.writerow([
                "TF-IDF + LinearSVC",
                val_accuracy,
                val_f1,
            ])

    elapsed = time.time() - start_time

    log("\n=== BASELINE ЗАВЕРШЁН ===")

    log(f"Validation Accuracy: {val_accuracy:.4f}")
    log(f"Validation Macro-F1: {val_f1:.4f}")

    log(f"Время работы: {elapsed:.1f} сек.")
    log(f"Модель: {model_path}")
    log(f"Отчёт: {report_path}")
    log(f"Матрица: {matrix_path}")


if __name__ == "__main__":
    main()
