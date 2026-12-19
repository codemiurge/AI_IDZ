
import csv
import json
from pathlib import Path
from collections import defaultdict

import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

MODEL_PATH = MODEL_DIR / "tfidf_svm.joblib"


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
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    log("[1/5] Загружаем модель...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    artifact = joblib.load(MODEL_PATH)

    vectorizer = artifact["vectorizer"]
    classifier = artifact["classifier"]

    classes = list(classifier.classes_)

    log(f"Классов: {len(classes)}")

    log("\n[2/5] Загружаем валидационную выборку...")

    rows = read_csv(DATA_DIR / "validation.csv")

    texts = [row["text"] for row in rows]
    targets = [row["author"] for row in rows]

    # Преобразуем тексты в TF-IDF признаки.
    X = vectorizer.transform(texts)

    log(f"Фрагментов: {len(rows)}")

    log("\n[3/5] Получаем оценки классификатора...")

    # decision_function возвращает оценки по классам.
    scores = classifier.decision_function(X)

    fragment_predictions = classifier.predict(X)

    # Группируем фрагменты по произведениям.
    work_groups = defaultdict(list)

    for index, row in enumerate(rows):
        work_groups[row["work_id"]].append(index)

    log(f"Уникальных произведений: {len(work_groups)}")

    # --------------------------------------------------------
    # АГРЕГАЦИЯ ПО ПРОИЗВЕДЕНИЯМ
    # --------------------------------------------------------

    work_targets = []
    work_predictions = []

    work_results = []

    for work_id, indexes in work_groups.items():

        # Все фрагменты одного произведения
        # обязаны иметь одного автора.
        authors = {
            rows[index]["author"]
            for index in indexes
        }

        if len(authors) != 1:
            raise RuntimeError(
                f"Разные авторы в произведении {work_id}"
            )

        true_author = next(iter(authors))

        # Усредняем оценки SVM по всем фрагментам.
        mean_scores = scores[indexes].mean(axis=0)

        predicted_index = int(np.argmax(mean_scores))
        predicted_author = classes[predicted_index]

        # Дополнительно считаем обычное голосование.
        votes = [
            fragment_predictions[index]
            for index in indexes
        ]

        vote_counts = {
            author: votes.count(author)
            for author in classes
        }

        majority_author = max(
            classes,
            key=lambda author: (
                vote_counts[author],
                -classes.index(author),
            ),
        )

        work_targets.append(true_author)
        work_predictions.append(predicted_author)

        work_results.append({
            "work_id": work_id,
            "true_author": true_author,
            "predicted_author": predicted_author,
            "majority_vote_author": majority_author,
            "fragment_count": len(indexes),
            "correct": predicted_author == true_author,
        })

    # --------------------------------------------------------
    # МЕТРИКИ
    # --------------------------------------------------------

    log("\n[4/5] Рассчитываем метрики...")

    accuracy = accuracy_score(
        work_targets,
        work_predictions,
    )

    macro_f1 = f1_score(
        work_targets,
        work_predictions,
        labels=classes,
        average="macro",
        zero_division=0,
    )

    majority_accuracy = accuracy_score(
        work_targets,
        [item["majority_vote_author"] for item in work_results],
    )

    log("\n=== WORK-LEVEL CLASSIFICATION REPORT ===")

    log(
        classification_report(
            work_targets,
            work_predictions,
            labels=classes,
            target_names=classes,
            digits=4,
            zero_division=0,
        )
    )

    log(f"Work-level Accuracy: {accuracy:.4f}")
    log(f"Work-level Macro-F1: {macro_f1:.4f}")
    log(f"Majority-vote Accuracy: {majority_accuracy:.4f}")

    # --------------------------------------------------------
    # СОХРАНЕНИЕ
    # --------------------------------------------------------

    log("\n[5/5] Сохраняем результаты...")

    results_path = REPORTS_DIR / "baseline_work_predictions.csv"

    with open(
        results_path,
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=work_results[0].keys(),
        )

        writer.writeheader()
        writer.writerows(work_results)

    # Матрица ошибок по произведениям.
    cm = confusion_matrix(
        work_targets,
        work_predictions,
        labels=classes,
    )

    matrix_csv_path = REPORTS_DIR / "baseline_work_confusion.csv"

    with open(
        matrix_csv_path,
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.writer(file)

        writer.writerow(["Истинный автор / Предсказание"] + classes)

        for author, row in zip(classes, cm):
            writer.writerow([author] + row.tolist())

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

    ax.set_title("TF-IDF + LinearSVC — Work-level Validation")
    ax.set_xlabel("Предсказанный автор")
    ax.set_ylabel("Истинный автор")

    plt.tight_layout()

    plot_path = REPORTS_DIR / "baseline_work_confusion.png"

    plt.savefig(
        plot_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close()

    metrics = {
        "model": "TF-IDF + LinearSVC",
        "evaluation_level": "work",
        "number_of_works": len(work_groups),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "majority_vote_accuracy": majority_accuracy,
    }

    with open(
        REPORTS_DIR / "baseline_work_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metrics,
            file,
            ensure_ascii=False,
            indent=4,
        )

    log("\nГотово!")

    log(f"Результаты: {results_path}")
    log(f"Матрица: {matrix_csv_path}")
    log(f"График: {plot_path}")


if __name__ == "__main__":
    main()
