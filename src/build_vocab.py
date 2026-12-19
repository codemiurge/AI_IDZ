
import csv
import json
import hashlib

from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"


SPLITS = [
    "train",
    "validation",
    "test",
]


def log(message):
    print(message, flush=True)


def read_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def main():
    log("[1/5] Загружаем классы авторов...")

    classes_path = DATA_DIR / "classes.json"

    with open(classes_path, "r", encoding="utf-8") as file:
        classes = json.load(file)

    class_to_idx = {
        author: index
        for index, author in enumerate(classes)
    }

    log(f"Количество классов: {len(classes)}")

    # --------------------------------------------------------
    # ПРОВЕРКА ВЫБОРОК
    # --------------------------------------------------------

    log("\n[2/5] Проверяем CSV-файлы...")

    all_work_ids = {}
    all_fragment_hashes = {}

    split_rows = {}

    for split in SPLITS:
        path = DATA_DIR / f"{split}.csv"

        if not path.exists():
            raise FileNotFoundError(path)

        rows = read_csv(path)
        split_rows[split] = rows

        if not rows:
            raise RuntimeError(f"Выборка {split} пуста")

        log(f"{split}: {len(rows)} фрагментов")

        for row in rows:
            author = row["author"]
            work_id = row["work_id"]
            text = row["text"]

            if author not in class_to_idx:
                raise ValueError(
                    f"Неизвестный автор в {split}: {author}"
                )

            if not text.strip():
                raise ValueError(
                    f"Пустой фрагмент в {split}: {work_id}"
                )

            # Проверяем, что произведения не пересекаются
            # между обучением, валидацией и тестированием.
            previous_split = all_work_ids.get(work_id)

            if previous_split is not None and previous_split != split:
                raise RuntimeError(
                    f"Утечка произведения {work_id}: "
                    f"{previous_split} и {split}"
                )

            all_work_ids[work_id] = split

            # Проверяем точные дубликаты фрагментов.
            digest = hashlib.sha256(
                text.encode("utf-8")
            ).hexdigest()

            previous_fragment_split = all_fragment_hashes.get(digest)

            if (
                previous_fragment_split is not None
                and previous_fragment_split != split
            ):
                raise RuntimeError(
                    f"Обнаружен одинаковый фрагмент "
                    f"в {previous_fragment_split} и {split}"
                )

            all_fragment_hashes[digest] = split

    log("Пересечений произведений между выборками не обнаружено.")

    # --------------------------------------------------------
    # СТАТИСТИКА
    # --------------------------------------------------------

    log("\n[3/5] Анализируем распределение авторов...")

    for split, rows in split_rows.items():
        counts = Counter(row["author"] for row in rows)

        log(f"\n{split.upper()}:")

        for author in classes:
            log(f"  {author}: {counts[author]}")

    # --------------------------------------------------------
    # СОЗДАНИЕ СЛОВАРЯ
    # --------------------------------------------------------

    log("\n[4/5] Создаём словарь символов...")

    char_counts = Counter()

    for row in split_rows["train"]:
        char_counts.update(row["text"])

    # 0 зарезервирован для дополнения последовательностей.
    # 1 зарезервирован для неизвестных символов.
    char_to_idx = {
        "<PAD>": 0,
        "<UNK>": 1,
    }

    for index, char in enumerate(sorted(char_counts), start=2):
        char_to_idx[char] = index

    vocab = {
        "pad_token": "<PAD>",
        "unk_token": "<UNK>",
        "char_to_idx": char_to_idx,
    }

    with open(
        DATA_DIR / "vocab.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            vocab,
            file,
            ensure_ascii=False,
            indent=2,
        )

    with open(
        DATA_DIR / "label_to_idx.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            class_to_idx,
            file,
            ensure_ascii=False,
            indent=2,
        )

    # --------------------------------------------------------
    # СТАТИСТИКА ИТОГОВ
    # --------------------------------------------------------

    log("\n[5/5] Сохраняем статистику...")

    stats = {
        "authors": classes,
        "num_classes": len(classes),
        "vocab_size": len(char_to_idx),
        "train_fragments": len(split_rows["train"]),
        "validation_fragments": len(split_rows["validation"]),
        "test_fragments": len(split_rows["test"]),
        "unique_works": len(all_work_ids),
        "characters_in_train": sum(char_counts.values()),
        "fragment_length_min": min(
            len(row["text"]) for row in split_rows["train"]
        ),
        "fragment_length_max": max(
            len(row["text"]) for row in split_rows["train"]
        ),
    }

    with open(
        DATA_DIR / "stats.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            stats,
            file,
            ensure_ascii=False,
            indent=2,
        )

    log(f"\nРазмер словаря: {len(char_to_idx)} символов")
    log(f"Уникальных произведений: {len(all_work_ids)}")

    log("\nПодготовка словаря завершена!")
    log(f"Сохранено: {DATA_DIR / 'vocab.json'}")


if __name__ == "__main__":
    main()
