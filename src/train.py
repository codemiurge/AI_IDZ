
import csv
import json
import random
import time

from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

from dataset import CharacterDataset
from model import CharCNN


# ============================================================
# ПАРАМЕТРЫ
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

MAX_LENGTH = 1500
EMBEDDING_DIM = 24

BATCH_SIZE = 16
EPOCHS = 40

LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

PATIENCE = 7
RANDOM_SEED = 42

DEVICE = torch.device("cpu")


# ============================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def log(message):
    print(message, flush=True)


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    correct = 0

    all_predictions = []
    all_targets = []

    for inputs, targets in loader:

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            outputs = model(inputs)

            loss = criterion(outputs, targets)

            if training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                )

                optimizer.step()

        total_loss += loss.item() * inputs.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == targets).sum().item()

        all_predictions.extend(
            predictions.detach().cpu().tolist()
        )

        all_targets.extend(
            targets.detach().cpu().tolist()
        )

    average_loss = total_loss / len(loader.dataset)

    accuracy = correct / len(loader.dataset)

    macro_f1 = f1_score(
        all_targets,
        all_predictions,
        average="macro",
        zero_division=0,
    )

    return average_loss, accuracy, macro_f1


# ============================================================
# ОСНОВНАЯ ФУНКЦИЯ
# ============================================================

def main():
    set_seed(RANDOM_SEED)

    torch.set_num_threads(4)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    log("=== CHARCNN TRAINING ===")
    log(f"Устройство: {DEVICE}")

    # --------------------------------------------------------
    # МЕТАДАННЫЕ
    # --------------------------------------------------------

    with open(
        DATA_DIR / "vocab.json",
        "r",
        encoding="utf-8",
    ) as file:
        vocab = json.load(file)

    with open(
        DATA_DIR / "label_to_idx.json",
        "r",
        encoding="utf-8",
    ) as file:
        label_to_idx = json.load(file)

    vocab_size = len(vocab["char_to_idx"])
    num_classes = len(label_to_idx)

    classes = [
        author
        for author, index in sorted(
            label_to_idx.items(),
            key=lambda item: item[1],
        )
    ]

    log(f"Размер словаря: {vocab_size}")
    log(f"Количество авторов: {num_classes}")

    # --------------------------------------------------------
    # ЗАГРУЗКА ДАННЫХ
    # --------------------------------------------------------

    log("\nЗагружаем выборки...")

    train_dataset = CharacterDataset(
        DATA_DIR / "train.csv",
        DATA_DIR / "vocab.json",
        DATA_DIR / "label_to_idx.json",
        MAX_LENGTH,
    )

    val_dataset = CharacterDataset(
        DATA_DIR / "validation.csv",
        DATA_DIR / "vocab.json",
        DATA_DIR / "label_to_idx.json",
        MAX_LENGTH,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    # --------------------------------------------------------
    # БАЛАНСИРОВКА КЛАССОВ
    # --------------------------------------------------------

    class_counts = torch.bincount(
        train_dataset.labels,
        minlength=num_classes,
    ).float()

    class_weights = (
        len(train_dataset) / (num_classes * class_counts)
    )

    log("\nВеса классов:")

    for author, weight in zip(classes, class_weights):
        log(f"{author}: {weight.item():.3f}")

    # --------------------------------------------------------
    # СОЗДАНИЕ МОДЕЛИ
    # --------------------------------------------------------

    log("\nСоздаём нейросеть...")

    model = CharCNN(
        vocab_size=vocab_size,
        num_classes=num_classes,
        embedding_dim=EMBEDDING_DIM,
    ).to(DEVICE)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    log(f"Обучаемых параметров: {parameter_count:,}")

    # Функция потерь с весами классов.
    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=1,
    )

    # --------------------------------------------------------
    # ОБУЧЕНИЕ
    # --------------------------------------------------------

    log("\nНачинаем обучение...\n")

    best_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    history = []

    model_path = MODEL_DIR / "charcnn_best.pt"

    training_start = time.time()

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()

        train_loss, train_accuracy, train_f1 = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
        )

        val_loss, val_accuracy, val_f1 = run_epoch(
            model,
            val_loader,
            criterion,
        )

        scheduler.step(val_f1)

        current_lr = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_accuracy": train_accuracy,
            "val_accuracy": val_accuracy,
            "train_f1": train_f1,
            "val_f1": val_f1,
            "learning_rate": current_lr,
        })

        epoch_time = time.time() - epoch_start

        log(f"Эпоха {epoch}/{EPOCHS}")
        log(
            f"Train: Loss={train_loss:.4f}, "
            f"Accuracy={train_accuracy:.4f}, "
            f"Macro-F1={train_f1:.4f}"
        )
        log(
            f"Val:   Loss={val_loss:.4f}, "
            f"Accuracy={val_accuracy:.4f}, "
            f"Macro-F1={val_f1:.4f}"
        )
        log(f"Learning rate: {current_lr:.6f}")
        log(f"Время эпохи: {epoch_time:.1f} сек.\n")

        # Сохраняем лучшую модель по Macro-F1.
        if val_f1 > best_f1 + 0.0001:

            best_f1 = val_f1
            best_epoch = epoch

            epochs_without_improvement = 0

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "vocab_size": vocab_size,
                "num_classes": num_classes,
                "embedding_dim": EMBEDDING_DIM,
                "max_length": MAX_LENGTH,
                "classes": classes,
                "label_to_idx": label_to_idx,
                "char_to_idx": vocab["char_to_idx"],
                "best_epoch": best_epoch,
                "val_macro_f1": best_f1,
                "val_accuracy": val_accuracy,
            }

            torch.save(checkpoint, model_path)

            log("Сохранена новая лучшая модель!")

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            log("\nРанняя остановка: качество перестало улучшаться.")
            break

    # --------------------------------------------------------
    # СОХРАНЕНИЕ ИСТОРИИ
    # --------------------------------------------------------

    history_path = REPORTS_DIR / "training_history.csv"

    with open(
        history_path,
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=history[0].keys(),
        )

        writer.writeheader()
        writer.writerows(history)

    # --------------------------------------------------------
    # ГРАФИКИ
    # --------------------------------------------------------

    epochs_range = [
        item["epoch"] for item in history
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].plot(
        epochs_range,
        [item["train_loss"] for item in history],
        label="Train",
    )

    axes[0].plot(
        epochs_range,
        [item["val_loss"] for item in history],
        label="Validation",
    )

    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid()

    axes[1].plot(
        epochs_range,
        [item["train_accuracy"] for item in history],
        label="Train",
    )

    axes[1].plot(
        epochs_range,
        [item["val_accuracy"] for item in history],
        label="Validation",
    )

    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid()

    axes[2].plot(
        epochs_range,
        [item["val_f1"] for item in history],
        label="Validation Macro-F1",
    )

    axes[2].set_title("Macro-F1")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid()

    plt.tight_layout()

    plot_path = REPORTS_DIR / "learning_curves.png"

    plt.savefig(plot_path, dpi=150)
    plt.close()

    total_time = time.time() - training_start

    log("\n=== ОБУЧЕНИЕ ЗАВЕРШЕНО ===")
    log(f"Лучшая эпоха: {best_epoch}")
    log(f"Лучший Validation Macro-F1: {best_f1:.4f}")
    log(f"Время обучения: {total_time / 60:.1f} мин.")
    log(f"Модель: {model_path}")
    log(f"История: {history_path}")
    log(f"Графики: {plot_path}")

    log("\nТестовая выборка не использовалась.")


if __name__ == "__main__":
    main()
