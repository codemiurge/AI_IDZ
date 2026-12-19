
import csv
import hashlib
import json
import random
import re
import unicodedata

from collections import Counter
from pathlib import Path

from ruts.datasets import RussianLiterature


# ============================================================
# ПУТИ
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "RusLit"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"


# ============================================================
# ПАРАМЕТРЫ ЭКСПЕРИМЕНТА
# ============================================================

TARGET_AUTHORS = [
    "Антон Чехов",
    "Лев Толстой",
    "Фёдор Достоевский",
    "Максим Горький",
    "Валерий Брюсов",
    "Николай Гоголь",
]

RANDOM_SEED = 42

HEADER_TRIM_CHARS = 250

MIN_WORK_CHARS = 2500

CHUNK_SIZE = 1500
MIN_FRAGMENT_CHARS = 1200

MAX_FRAGMENTS_PER_WORK = 30

EXCLUDED_WORKS = {
    ("Николай Гоголь", "ночь перед рождеством"),
}


# ============================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================

def log(message):
    print(message, flush=True)


def normalize_title(title):
    title = str(title).casefold().replace("ё", "е")
    return re.sub(r"\s+", " ", title).strip()


def normalize_text(text):
    text = unicodedata.normalize("NFC", str(text))

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    text = text.replace("\t", " ")

    text = re.sub(r" {2,}", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def split_into_chunks(text):
    """
    Нарезает произведение на непересекающиеся
    фрагменты примерно по CHUNK_SIZE символов.
    """

    chunks = []

    start = 0

    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))

        # Стараемся не разрезать последнее слово.
        if end < len(text):
            search_start = start + int(CHUNK_SIZE * 0.85)

            space_pos = text.rfind(" ", search_start, end)
            newline_pos = text.rfind("\n", search_start, end)

            cut_pos = max(space_pos, newline_pos)

            if cut_pos > start:
                end = cut_pos

        chunk = text[start:end].strip()

        if len(chunk) >= MIN_FRAGMENT_CHARS:
            chunks.append(chunk)

        start = end

    return chunks


def limit_chunks(chunks):
    """
    Если произведение слишком длинное,
    равномерно выбираем не более N фрагментов.
    """

    if len(chunks) <= MAX_FRAGMENTS_PER_WORK:
        return list(enumerate(chunks))

    total = len(chunks)
    count = MAX_FRAGMENTS_PER_WORK

    indexes = [
        round(i * (total - 1) / (count - 1))
        for i in range(count)
    ]

    return [(index, chunks[index]) for index in indexes]


def save_csv(path, rows, fields):
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# ОСНОВНАЯ ПОДГОТОВКА
# ============================================================

def main():
    random.seed(RANDOM_SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    log("[1/6] Подключаем датасет...")

    dataset = RussianLiterature(data_dir=DATA_DIR)

    if not dataset.check_data():
        raise RuntimeError("Проверка датасета не пройдена")

    log("[2/6] Получаем произведения прозы...")

    records = list(dataset.get_records(genre="prose"))

    log(f"Получено произведений: {len(records)}")

    # --------------------------------------------------------
    # ФИЛЬТРАЦИЯ И ОЧИСТКА
    # --------------------------------------------------------

    log("\n[3/6] Фильтруем авторов и очищаем тексты...")

    works = []
    skipped = []

    seen_hashes = {}

    for record in records:
        author = record["author"]
        title = record["title"]

        if author not in TARGET_AUTHORS:
            continue

        title_key = normalize_title(title)

        if (author, title_key) in EXCLUDED_WORKS:
            skipped.append({
                "author": author,
                "title": title,
                "reason": "Известное пересечение с другим произведением",
            })
            continue

        text = normalize_text(record["text"])

        # Удаляем одинаковый по размеру начальный участок
        # каждого произведения, чтобы снизить риск утечки.
        text = text[HEADER_TRIM_CHARS:].strip()

        if len(text) < MIN_WORK_CHARS:
            skipped.append({
                "author": author,
                "title": title,
                "reason": "Недостаточная длина текста",
            })
            continue

        digest = hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()

        if digest in seen_hashes:
            skipped.append({
                "author": author,
                "title": title,
                "reason": "Дубликат текста",
            })
            continue

        seen_hashes[digest] = title

        source_file = str(
            record.get("file")
            or record.get("id")
            or f"{author}/{title}"
        )

        work_id = hashlib.sha1(
            source_file.encode("utf-8")
        ).hexdigest()[:12]

        works.append({
            "work_id": work_id,
            "author": author,
            "title": title,
            "text": text,
            "source_file": source_file,
            "split": None,
        })

    # Проверяем количество произведений каждого автора.
    author_counts = Counter(
        work["author"] for work in works
    )

    log("\nКоличество произведений после фильтрации:")

    for author in TARGET_AUTHORS:
        count = author_counts[author]
        log(f"{author}: {count}")

        if count < 4:
            raise RuntimeError(
                f"Недостаточно произведений для автора {author}: {count}"
            )

    # --------------------------------------------------------
    # РАЗДЕЛЕНИЕ ПО ПРОИЗВЕДЕНИЯМ
    # --------------------------------------------------------

    log("\n[4/6] Разделяем произведения на выборки...")

    for author in TARGET_AUTHORS:
        author_works = [
            work for work in works
            if work["author"] == author
        ]

        author_works.sort(key=lambda work: work["work_id"])

        rng = random.Random(f"{RANDOM_SEED}:{author}")
        rng.shuffle(author_works)

        total = len(author_works)

        test_count = max(1, round(total * 0.15))
        val_count = max(1, round(total * 0.15))

        test_works = author_works[:test_count]

        val_works = author_works[
            test_count:test_count + val_count
        ]

        train_works = author_works[
            test_count + val_count:
        ]

        for work in train_works:
            work["split"] = "train"

        for work in val_works:
            work["split"] = "validation"

        for work in test_works:
            work["split"] = "test"

        log(
            f"{author}: train={len(train_works)}, "
            f"validation={len(val_works)}, "
            f"test={len(test_works)}"
        )

    # --------------------------------------------------------
    # НАРЕЗКА НА ФРАГМЕНТЫ
    # --------------------------------------------------------

    log("\n[5/6] Формируем текстовые фрагменты...")

    split_rows = {
        "train": [],
        "validation": [],
        "test": [],
    }

    work_report = []

    for work in works:
        chunks = split_into_chunks(work["text"])
        selected_chunks = limit_chunks(chunks)

        if not selected_chunks:
            skipped.append({
                "author": work["author"],
                "title": work["title"],
                "reason": "Не удалось сформировать фрагменты",
            })
            continue

        work_report.append({
            "work_id": work["work_id"],
            "author": work["author"],
            "title": work["title"],
            "split": work["split"],
            "characters": len(work["text"]),
            "fragments": len(selected_chunks),
            "source_file": work["source_file"],
        })

        for fragment_index, chunk in selected_chunks:
            split_rows[work["split"]].append({
                "text": chunk,
                "author": work["author"],
                "work_id": work["work_id"],
                "title": work["title"],
                "fragment_index": fragment_index,
            })

    # --------------------------------------------------------
    # СОХРАНЕНИЕ
    # --------------------------------------------------------

    log("\n[6/6] Сохраняем результаты...")

    fields = [
        "text",
        "author",
        "work_id",
        "title",
        "fragment_index",
    ]

    for split_name, rows in split_rows.items():
        random.Random(
            f"{RANDOM_SEED}:{split_name}"
        ).shuffle(rows)

        output_path = OUTPUT_DIR / f"{split_name}.csv"

        save_csv(output_path, rows, fields)

        authors_in_split = Counter(
            row["author"] for row in rows
        )

        unique_works = len({
            row["work_id"] for row in rows
        })

        log(f"\n{split_name.upper()}:")
        log(f"Фрагментов: {len(rows)}")
        log(f"Произведений: {unique_works}")

        for author in TARGET_AUTHORS:
            log(
                f"  {author}: "
                f"{authors_in_split[author]} фрагментов"
            )

        log(f"Файл: {output_path}")

    save_csv(
        REPORTS_DIR / "work_split.csv",
        work_report,
        [
            "work_id",
            "author",
            "title",
            "split",
            "characters",
            "fragments",
            "source_file",
        ],
    )

    save_csv(
        REPORTS_DIR / "skipped_works.csv",
        skipped,
        ["author", "title", "reason"],
    )

    with open(
        OUTPUT_DIR / "classes.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            TARGET_AUTHORS,
            file,
            ensure_ascii=False,
            indent=4,
        )

    log("\nПодготовка данных завершена!")


if __name__ == "__main__":
    main()
