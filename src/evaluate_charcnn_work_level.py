
import csv
import json

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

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


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

MODEL_PATH = MODEL_DIR / "charcnn_best.pt"

BATCH_SIZE = 32

DEVICE = torch.device("cpu")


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


def evaluate_method(
    name,
    classes,
    targets,
    predictions,
):
    accuracy = accuracy_score(targets, predictions)

    macro_f1 = f1_score(
        targets,
        predictions,
        labels=classes,
        average="macro",
        zero_division=0,
    )

    log(f"\n=== {name} ===")

    log(
        classification_report(
            targets,
            predictions,
            labels=classes,
            target_names=classes,
            digits=4,
            zero_division=0,
        )
    )

    log(f"Work-level Accuracy: {accuracy:.4f}")
    log(f"Work-level Macro-F1: {macro_f1:.4f}")

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
    }


def save_confusion_matrix(targets, predictions, classes, path):
    cm = confusion_matrix(
        targets,
        predictions,
        labels=classes,
    )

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

    ax.set_title("CharCNN — Work-level Validation")
    ax.set_xlabel("Предсказанный автор")
    ax.set_ylabel("Истинный автор")

    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()

    return cm


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. ЗАГРУЗКА МОДЕЛИ
    # --------------------------------------------------------

    log("[1/5] Загружаем checkpoint...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    classes = checkpoint["classes"]

    model = CharCNN(
        vocab_size=checkpoint["vocab_size"],
        num_classes=checkpoint["num_classes"],
        embedding_dim=checkpoint["embedding_dim"],
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(DEVICE)
    model.eval()

    log(f"Лучшая эпоха: {checkpoint['best_epoch']}")
    log(
        f"Validation Macro-F1 при сохранении: "
        f"{checkpoint['val_macro_f1']:.4f}"
    )

    # --------------------------------------------------------
    # 2. ЗАГРУЗКА ВАЛИДАЦИИ
    # --------------------------------------------------------

    log("\n[2/5] Загружаем validation...")

    validation_path = DATA_DIR / "validation.csv"

    rows = read_csv(validation_path)

    dataset = CharacterDataset(
        validation_path,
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

    all_probabilities = []
    all_predictions = []

    with torch.inference_mode():

        for batch_index, (inputs, targets) in enumerate(loader, 1):

            inputs = inputs.to(DEVICE)

            logits = model(inputs)

            probabilities = torch.softmax(logits, dim=1)

            predictions = probabilities.argmax(dim=1)

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            if batch_index % 5 == 0:
                log(
                    f"Обработано батчей: "
                    f"{batch_index}/{len(loader)}"
                )

    all_probabilities = np.asarray(all_probabilities)
    all_predictions = np.asarray(all_predictions)

    if len(rows) != len(all_predictions):
        raise RuntimeError(
            "Количество предсказаний не совпадает с CSV"
        )

    # --------------------------------------------------------
    # 4. ГРУППИРОВКА ПО ПРОИЗВЕДЕНИЯМ
    # --------------------------------------------------------

    log("\n[4/5] Группируем фрагменты по произведениям...")

    work_groups = defaultdict(list)

    for index, row in enumerate(rows):
        work_groups[row["work_id"]].append(index)

    work_targets = []

    mean_probability_predictions = []
    majority_predictions = []

    work_results = []

    for work_id, indexes in work_groups.items():

        authors = {
            rows[index]["author"]
            for index in indexes
        }

        if len(authors) != 1:
            raise RuntimeError(
                f"Разные авторы в произведении {work_id}"
            )

        true_author = next(iter(authors))

        # Способ 1: усредняем вероятности всех фрагментов.
        mean_probs = all_probabilities[indexes].mean(axis=0)

        mean_pred_index = int(np.argmax(mean_probs))
        mean_pred_author = classes[mean_pred_index]

        # Способ 2: голосование отдельных предсказаний.
        votes = all_predictions[indexes]

        vote_counts = np.bincount(
            votes,
            minlength=len(classes),
        )

        majority_index = int(np.argmax(vote_counts))
        majority_author = classes[majority_index]

        work_targets.append(true_author)

        mean_probability_predictions.append(mean_pred_author)
        majority_predictions.append(majority_author)

        work_results.append({
            "work_id": work_id,
            "true_author": true_author,
            "mean_probability_author": mean_pred_author,
            "majority_vote_author": majority_author,
            "fragment_count": len(indexes),
            "mean_probability_correct": (
                mean_pred_author == true_author
            ),
            "majority_vote_correct": (
                majority_author == true_author
            ),
        })

    # --------------------------------------------------------
    # МЕТРИКИ
    # --------------------------------------------------------

    mean_metrics = evaluate_method(
        "MEAN PROBABILITY",
        classes,
        work_targets,
        mean_probability_predictions,
    )

    majority_metrics = evaluate_method(
        "MAJORITY VOTE",
        classes,
        work_targets,
        majority_predictions,
    )

    # --------------------------------------------------------
    # СОХРАНЕНИЕ
    # --------------------------------------------------------

    log("\n[5/5] Сохраняем результаты...")

    results_path = REPORTS_DIR / "charcnn_work_predictions.csv"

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

    mean_matrix = save_confusion_matrix(
        work_targets,
        mean_probability_predictions,
        classes,
        REPORTS_DIR / "charcnn_work_confusion_mean.png",
    )

    majority_matrix = confusion_matrix(
        work_targets,
        majority_predictions,
        labels=classes,
    )

    comparison = {
        "model": "CharCNN",
        "evaluation_level": "work",
        "number_of_works": len(work_groups),
        "mean_probability": mean_metrics,
        "majority_vote": majority_metrics,
    }

    with open(
        REPORTS_DIR / "charcnn_work_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            comparison,
            file,
            ensure_ascii=False,
            indent=4,
        )

    log("\n=== РЕЗУЛЬТАТЫ СОХРАНЕНЫ ===")
    log(f"Количество произведений: {len(work_groups)}")
    log(f"Предсказания: {results_path}")
    log(
        "Матрица ошибок: "
        f"{REPORTS_DIR / 'charcnn_work_confusion_mean.png'}"
    )
    log(
        "Метрики: "
        f"{REPORTS_DIR / 'charcnn_work_metrics.json'}"
    )


if __name__ == "__main__":
    main()
