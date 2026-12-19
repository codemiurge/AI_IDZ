
import csv
import hashlib
from itertools import combinations
from pathlib import Path, PurePosixPath

from ruts.datasets import RussianLiterature


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "raw" / "RusLit"
SPLIT_FILE = ROOT / "reports" / "work_split.csv"

MAPPING_REPORT = ROOT / "reports" / "overlap_mapping.csv"
OVERLAP_REPORT = ROOT / "reports" / "overlap_audit.csv"

# Порог используется только для классификации коротких текстов в отчёте.
# На проверку полного вхождения он больше не влияет.
SHORT_TEXT_THRESHOLD = 3000


def normalize_path(value):
    """Приводит абсолютные и относительные пути к единому виду."""
    if not value:
        return ""

    parts = list(
        PurePosixPath(str(value).replace("\\", "/")).parts
    )
    parts = [
        part for part in parts
        if part not in ("", ".", "/")
    ]

    lowered = [part.casefold() for part in parts]

    if "russian_literature" in lowered:
        index = lowered.index("russian_literature")
        parts = parts[index + 1:]

    return "/".join(part.casefold() for part in parts)


def normalize_text(text):
    """Удаляет пробелы и пунктуацию, оставляя буквы и цифры."""
    return "".join(
        char.lower()
        for char in text
        if char.isalnum()
    )


def read_split():
    with SPLIT_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        return list(csv.DictReader(file))


def load_ruslit_records():
    dataset = RussianLiterature(data_dir=DATA_DIR)

    if not dataset.check_data():
        raise RuntimeError("RusLit не прошёл проверку данных.")

    return list(dataset.get_records(genre="prose"))


def build_record_index(records):
    """Создаёт индекс записей RusLit по относительным путям."""
    index = {}

    for record in records:
        record_id = normalize_path(record.get("id"))
        record_file = normalize_path(record.get("file"))

        if record_id:
            index[record_id] = record

        if record_file:
            index[record_file] = record

    return index


def match_record(row, record_index):
    """Находит запись RusLit по source_file из work_split.csv."""
    source_file = normalize_path(row.get("source_file"))

    if source_file and source_file in record_index:
        return record_index[source_file]

    return None


def save_csv(path, rows, fieldnames):
    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    print("[1/6] Загружаем информацию о разделении...")

    split_rows = read_split()
    print(f"Произведений в отчёте: {len(split_rows)}")

    print("\n[2/6] Загружаем тексты RusLit...")

    records = load_ruslit_records()
    print(f"Записей в RusLit: {len(records)}")

    record_index = build_record_index(records)

    print("\n[3/6] Сопоставляем произведения...")

    matched_works = []
    mapping_rows = []

    for row in split_rows:
        record = match_record(row, record_index)

        if record is None:
            mapping_rows.append({
                "work_id": row["work_id"],
                "author": row["author"],
                "title": row["title"],
                "split": row["split"],
                "source_file": row["source_file"],
                "match_status": "not_found",
                "original_characters": row["characters"],
                "normalized_characters": 0,
            })
            continue

        text = record.get("text") or ""
        normalized = normalize_text(text)

        work = {
            "work_id": row["work_id"],
            "author": row["author"],
            "title": row["title"],
            "split": row["split"],
            "source_file": row["source_file"],
            "normalized": normalized,
            "normalized_length": len(normalized),
        }

        matched_works.append(work)

        if not normalized:
            status = "empty_text"
        elif len(normalized) < SHORT_TEXT_THRESHOLD:
            status = "matched_short"
        else:
            status = "matched"

        mapping_rows.append({
            "work_id": row["work_id"],
            "author": row["author"],
            "title": row["title"],
            "split": row["split"],
            "source_file": row["source_file"],
            "match_status": status,
            "original_characters": row["characters"],
            "normalized_characters": len(normalized),
        })

    matched_count = len(matched_works)
    unmatched_count = len(split_rows) - matched_count

    short_count = sum(
        0 < work["normalized_length"] < SHORT_TEXT_THRESHOLD
        for work in matched_works
    )

    empty_count = sum(
        work["normalized_length"] == 0
        for work in matched_works
    )

    print(f"Сопоставлено: {matched_count}")
    print(f"Не сопоставлено: {unmatched_count}")
    print(f"Коротких текстов: {short_count}")
    print(f"Пустых текстов: {empty_count}")

    save_csv(
        MAPPING_REPORT,
        mapping_rows,
        [
            "work_id",
            "author",
            "title",
            "split",
            "source_file",
            "match_status",
            "original_characters",
            "normalized_characters",
        ]
    )

    print(f"\nОтчёт сопоставления: {MAPPING_REPORT}")

    print("\n[4/6] Ищем полные дубликаты и вложенные произведения...")

    overlap_rows = []

    # Проверка полных дубликатов по SHA-256.
    hash_groups = {}

    for work in matched_works:
        normalized = work["normalized"]

        if not normalized:
            continue

        digest = hashlib.sha256(
            normalized.encode("utf-8")
        ).hexdigest()

        hash_groups.setdefault(digest, []).append(work)

    for group in hash_groups.values():
        if len(group) < 2:
            continue

        for first, second in combinations(group, 2):
            overlap_rows.append({
                "work_id_1": first["work_id"],
                "author_1": first["author"],
                "title_1": first["title"],
                "split_1": first["split"],
                "work_id_2": second["work_id"],
                "author_2": second["author"],
                "title_2": second["title"],
                "split_2": second["split"],
                "overlap_type": "exact_duplicate",
                "shorter_length": min(
                    first["normalized_length"],
                    second["normalized_length"]
                ),
                "cross_split": first["split"] != second["split"],
            })

    # ВАЖНО: проверяем все непустые произведения,
    # в том числе короткие рассказы менее 3000 символов.
    eligible_works = [
        work for work in matched_works
        if work["normalized_length"] > 0
    ]

    print(
        "Произведений, участвующих в проверке вхождений: "
        f"{len(eligible_works)}"
    )

    for first, second in combinations(eligible_works, 2):
        text_1 = first["normalized"]
        text_2 = second["normalized"]

        # Равные по длине тексты уже проверены через хеши.
        if len(text_1) == len(text_2):
            continue

        if len(text_1) < len(text_2):
            shorter, longer = first, second
        else:
            shorter, longer = second, first

        if shorter["normalized"] in longer["normalized"]:
            overlap_rows.append({
                "work_id_1": shorter["work_id"],
                "author_1": shorter["author"],
                "title_1": shorter["title"],
                "split_1": shorter["split"],
                "work_id_2": longer["work_id"],
                "author_2": longer["author"],
                "title_2": longer["title"],
                "split_2": longer["split"],
                "overlap_type": "full_containment",
                "shorter_length": shorter["normalized_length"],
                "cross_split": shorter["split"] != longer["split"],
            })

    print("\n[5/6] Сохраняем результаты...")

    save_csv(
        OVERLAP_REPORT,
        overlap_rows,
        [
            "work_id_1",
            "author_1",
            "title_1",
            "split_1",
            "work_id_2",
            "author_2",
            "title_2",
            "split_2",
            "overlap_type",
            "shorter_length",
            "cross_split",
        ]
    )

    print(f"Отчёт совпадений: {OVERLAP_REPORT}")

    print("\n[6/6] Итоги аудита...")

    exact_count = sum(
        row["overlap_type"] == "exact_duplicate"
        for row in overlap_rows
    )

    containment_count = sum(
        row["overlap_type"] == "full_containment"
        for row in overlap_rows
    )

    cross_split_count = sum(
        row["cross_split"]
        for row in overlap_rows
    )

    print(f"Всего произведений в split: {len(split_rows)}")
    print(f"Успешно сопоставлено: {matched_count}")
    print(f"Не сопоставлено: {unmatched_count}")
    print(f"Коротких текстов: {short_count}")
    print(f"Пустых текстов: {empty_count}")
    print(f"Полных дубликатов: {exact_count}")
    print(f"Полных вхождений: {containment_count}")
    print(f"Совпадений между разными выборками: {cross_split_count}")

    if unmatched_count:
        print(
            "\nВНИМАНИЕ: есть несопоставленные произведения. "
            "Проверьте overlap_mapping.csv."
        )

    if cross_split_count:
        print(
            "\nВНИМАНИЕ: найдены совпадения между train, "
            "validation и test."
        )
    else:
        print(
            "\nСовпадений между разными выборками "
            "в рамках проведённой проверки не найдено."
        )

    print("\nАудит завершён!")


if __name__ == "__main__":
    main()
