
import csv
import json

from pathlib import Path

import matplotlib.pyplot as plt
import torch

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from dataset import CharacterDataset
from model import CharCNN


# ============================================================
# ПУТИ И ПАРАМЕТРЫ
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

CHECKPOINT_PATH = MODEL_DIR / "charcnn_best.pt"

BATCH_SIZE = 32

DEVICE = torch.device("cpu")


def log(message):
    print(message, flush=True)


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. ЗАГРУЗКА ОБУЧЕННОЙ МОДЕЛИ
    # --------------------------------------------------------

    log("[1/5] Загружаем checkpoint...")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    classes = checkpoint["classes"]

    num_classes = checkpoint["num_classes"]

    model = CharCNN(
        vocab_size=checkpoint["vocab_size"],
        num_classes=num_classes,
        embedding_dim=checkpoint["embedding_dim"],
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(DEVICE)
    model.eval()

    log(f"Модель загружена: {CHECKPOINT_PATH}")
    log(f"Лучшая эпоха: {checkpoint['best_epoch']}")
    log(
        "Macro-F1 при сохранении: "
        f"{checkpoint['val_macro_f1']:.4f}"
    )

    # --------------------------------------------------------
    # 2. ЗАГРУЗКА ВАЛИДАЦИОННОЙ ВЫБОРКИ
    # --------------------------------------------------------

    log("\n[2/5] Загружаем validation...")

    dataset = CharacterDataset(
        DATA_DIR / "validation.csv",
        DATA_DIR / "vocab.json",
        DATA_DIR / "label_to_idx.json",
        max_length=checkpoint["max_length"],
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    # --------------------------------------------------------
    # 3. ПОЛУЧЕНИЕ ПРЕДСКАЗАНИЙ
    # --------------------------------------------------------

    log("\n[3/5] Выполняем классификацию...")

    all_predictions = []
    all_targets = []

    with torch.inference_mode():

        for batch_index, (inputs, targets) in enumerate(loader, 1):

            inputs = inputs.to(DEVICE)

            outputs = model(inputs)

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_targets.extend(
                targets.tolist()
            )

            if batch_index % 5 == 0:
                log(
                    f"Обработано батчей: {batch_index}"
                    f"/{len(loader)}"
                )

    # --------------------------------------------------------
    # 4. МЕТРИКИ
    # --------------------------------------------------------

    log("\n[4/5] Рассчитываем метрики...")

    labels = list(range(num_classes))

    accuracy = accuracy_score(
        all_targets,
        all_predictions,
    )

    macro_f1 = f1_score(
        all_targets,
        all_predictions,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    report_text = classification_report(
        all_targets,
        all_predictions,
        labels=labels,
        target_names=classes,
        digits=4,
        zero_division=0,
    )

    report_dict = classification_report(
        all_targets,
        all_predictions,
        labels=labels,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )

    log("\n=== CLASSIFICATION REPORT ===")
    log(report_text)

    log(f"Accuracy: {accuracy:.4f}")
    log(f"Macro-F1: {macro_f1:.4f}")

    # Сохраняем отчёт в CSV.
    report_path = REPORTS_DIR / "validation_report.csv"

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

        for average in ["macro avg", "weighted avg"]:
            writer.writerow({
                "author": average,
                **report_dict[average],
            })

    # --------------------------------------------------------
    # 5. CONFUSION MATRIX
    # --------------------------------------------------------

    log("\n[5/5] Строим матрицу ошибок...")

    cm = confusion_matrix(
        all_targets,
        all_predictions,
        labels=labels,
    )

    # Сохраняем числовую матрицу.
    matrix_csv_path = REPORTS_DIR / "confusion_matrix.csv"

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

    # График с абсолютными значениями.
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

    ax.set_title("CharCNN — Confusion Matrix (Validation)")
    ax.set_xlabel("Предсказанный автор")
    ax.set_ylabel("Истинный автор")

    plt.tight_layout()

    plt.savefig(
        REPORTS_DIR / "confusion_matrix.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close()

    # Нормализованная матрица:
    # показывает долю предсказаний для каждого реального автора.
    normalized_cm = confusion_matrix(
        all_targets,
        all_predictions,
        labels=labels,
        normalize="true",
    )

    fig, ax = plt.subplots(figsize=(11, 8))

    display = ConfusionMatrixDisplay(
        confusion_matrix=normalized_cm,
        display_labels=classes,
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        values_format=".2f",
        colorbar=False,
    )

    ax.set_title("CharCNN — Normalized Confusion Matrix")
    ax.set_xlabel("Предсказанный автор")
    ax.set_ylabel("Истинный автор")

    plt.tight_layout()

    plt.savefig(
        REPORTS_DIR / "confusion_matrix_normalized.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------------
    # СОХРАНЕНИЕ ОБЩИХ РЕЗУЛЬТАТОВ
    # --------------------------------------------------------

    metrics = {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "checkpoint_epoch": checkpoint["best_epoch"],
        "checkpoint_validation_macro_f1": checkpoint["val_macro_f1"],
        "samples": len(all_targets),
        "authors": classes,
    }

    with open(
        REPORTS_DIR / "validation_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metrics,
            file,
            ensure_ascii=False,
            indent=4,
        )

    log("\n=== ГОТОВО ===")

    log(f"Accuracy: {accuracy:.4f}")
    log(f"Macro-F1: {macro_f1:.4f}")

    log(f"\nОтчёт: {report_path}")
    log(f"Матрица: {matrix_csv_path}")
    log(
        f"График: "
        f"{REPORTS_DIR / 'confusion_matrix.png'}"
    )
    log(
        f"Нормализованный график: "
        f"{REPORTS_DIR / 'confusion_matrix_normalized.png'}"
    )


if __name__ == "__main__":
    main()
