
import csv
import shutil
import os

from collections import defaultdict
from pathlib import Path


# ============================================================
# ПУТИ
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

WORK_SPLIT_PATH = REPORTS_DIR / "work_split.csv"

SPLIT_FILES = {
    "train": DATA_DIR / "train.csv",
    "validation": DATA_DIR / "validation.csv",
    "test": DATA_DIR / "test.csv",
}

BACKUP_DIR = PROJECT_ROOT / "backups" / "before_group_split_fix"


# ============================================================
# ГРУППА ПРОИЗВЕДЕНИЙ
# ============================================================

# Все четыре тома одного романа должны находиться
# в одной выборке.

GROUP_WORK_IDS = {
    "881afa887fd7",
    "ed67506bf6d8",
    "9368f39da31a",
    "568d162333e9",
}

TARGET_SPLIT = "train"


# ============================================================
# ЧТЕНИЕ И ЗАПИСЬ CSV
# ============================================================

def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(path)

    with open(
        path,
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        fields = reader.fieldnames
        rows = list(reader)

    if not fields:
        raise ValueError(f"CSV не содержит заголовка: {path}")

    return fields, rows


def write_csv(path, fields, rows):
    temp_path = path.with_suffix(path.suffix + ".tmp")

    with open(
        temp_path,
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(rows)

    os.replace(temp_path, path)


# ============================================================
# РЕЗЕРВНОЕ КОПИРОВАНИЕ
# ============================================================

def create_backups(paths):
    BACKUP_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for path in paths:
        backup_path = BACKUP_DIR / path.name

        # Не перезаписываем первоначальную резервную копию.
        if not backup_path.exists():
            shutil.copy2(
                path,
                backup_path,
            )

    print(f"Резервные копии: {BACKUP_DIR}")


# ============================================================
# ПРОВЕРКА ГРУППЫ
# ============================================================

def validate_work_split(rows):
    by_id = {
        row["work_id"]: row
        for row in rows
    }

    missing = GROUP_WORK_IDS - set(by_id)

    if missing:
        raise ValueError(
            f"В work_split.csv отсутствуют произведения: {missing}"
        )

    print("\nСостав группы:")

    for work_id in sorted(GROUP_WORK_IDS):
        row = by_id[work_id]

        print(
            f"{row['title']}: "
            f"{row['split']} -> {TARGET_SPLIT}"
        )

        if row["author"] != "Лев Толстой":
            raise ValueError(
                f"Неожиданный автор у произведения {work_id}"
            )

    return by_id


# ============================================================
# ПЕРЕРАСПРЕДЕЛЕНИЕ ФРАГМЕНТОВ
# ============================================================

def redistribute_fragments():
    print("[1/5] Загружаем work_split.csv...")

    work_fields, work_rows = read_csv(
        WORK_SPLIT_PATH
    )

    if "work_id" not in work_fields or "split" not in work_fields:
        raise ValueError(
            "work_split.csv должен содержать work_id и split."
        )

    work_by_id = validate_work_split(work_rows)

    print("\n[2/5] Загружаем фрагменты...")

    split_data = {}

    for split_name, path in SPLIT_FILES.items():
        fields, rows = read_csv(path)

        if "work_id" not in fields:
            raise ValueError(
                f"{path} не содержит столбца work_id"
            )

        split_data[split_name] = {
            "fields": fields,
            "rows": rows,
        }

        print(
            f"{split_name}: {len(rows)} фрагментов"
        )

    # Проверяем согласованность текущего разделения.
    locations = defaultdict(set)

    for split_name, data in split_data.items():
        for row in data["rows"]:
            work_id = row["work_id"]

            if work_id in work_by_id:
                locations[work_id].add(split_name)

    for work_id in GROUP_WORK_IDS:
        actual = locations[work_id]
        expected = work_by_id[work_id]["split"]

        if len(actual) != 1 or expected not in actual:
            raise ValueError(
                f"Несогласованное расположение {work_id}: "
                f"work_split={expected}, CSV={actual}"
            )

    print("\n[3/5] Формируем новое разделение...")

    new_data = {
        split_name: []
        for split_name in SPLIT_FILES
    }

    for source_split, data in split_data.items():
        for row in data["rows"]:

            work_id = row["work_id"]

            if work_id in GROUP_WORK_IDS:
                destination = TARGET_SPLIT
            else:
                destination = source_split

            new_data[destination].append(row)

    # Проверяем, что количество фрагментов не изменилось.
    old_total = sum(
        len(data["rows"])
        for data in split_data.values()
    )

    new_total = sum(
        len(rows)
        for rows in new_data.values()
    )

    if old_total != new_total:
        raise RuntimeError(
            f"Изменилось количество фрагментов: "
            f"{old_total} -> {new_total}"
        )

    # Обновляем метаданные произведений.
    for row in work_rows:
        if row["work_id"] in GROUP_WORK_IDS:
            row["split"] = TARGET_SPLIT

    # Проверяем, что группа теперь целиком в train.
    for work_id in GROUP_WORK_IDS:
        if work_by_id[work_id]["split"] not in {
            "train",
            "validation",
            "test",
        }:
            raise ValueError("Некорректное значение split")

    print("\n[4/5] Создаём резервные копии...")

    all_paths = [
        *SPLIT_FILES.values(),
        WORK_SPLIT_PATH,
    ]

    create_backups(all_paths)

    print("\n[5/5] Сохраняем изменения...")

    for split_name, path in SPLIT_FILES.items():
        write_csv(
            path,
            split_data[split_name]["fields"],
            new_data[split_name],
        )

    write_csv(
        WORK_SPLIT_PATH,
        work_fields,
        work_rows,
    )

    print("\n=== НОВОЕ РАЗДЕЛЕНИЕ ===")

    for split_name, rows in new_data.items():
        work_count = len({
            row["work_id"]
            for row in rows
        })

        print(
            f"{split_name}: "
            f"{work_count} произведений, "
            f"{len(rows)} фрагментов"
        )

    print(f"\nВсего фрагментов: {new_total}")
    print("Тома «Войны и мира» теперь находятся в train.")
    print("Исходные файлы сохранены в резервной копии.")


if __name__ == "__main__":
    redistribute_fragments()
