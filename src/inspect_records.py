
from pathlib import Path
from collections import Counter

from ruts.datasets import RussianLiterature


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ВАЖНО: указываем RusLit, а не russian_literature.
# Библиотека сама добавляет russian_literature к этому пути.
DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "RusLit"
)


def main():
    print("[1/3] Подключаем датасет...", flush=True)

    dataset = RussianLiterature(data_dir=DATA_DIR)

    print(f"Путь к данным: {dataset.filepath}", flush=True)
    print("Проверка данных:", dataset.check_data(), flush=True)

    print("\n[2/3] Загружаем записи...", flush=True)

    records = list(dataset.get_records())

    print(f"Всего записей: {len(records)}", flush=True)

    genre_counts = Counter(
        record["genre"] for record in records
    )

    print("\nКоличество произведений по жанрам:")

    for genre, count in sorted(genre_counts.items()):
        print(f"{genre}: {count}")

    prose_records = [
        record for record in records
        if record["genre"] == "prose"
    ]

    author_counts = Counter(
        record["author"] for record in prose_records
    )

    print("\n[3/3] Авторы и количество произведений прозы:")

    for author, count in sorted(
        author_counts.items(),
        key=lambda item: item[1],
        reverse=True
    ):
        print(f"{author}: {count}")

    print("\nПримеры произведений, отнесённых к драме:")

    drama_records = [
        record for record in records
        if record["genre"] == "drama"
    ]

    for record in drama_records:
        print(
            f"{record['author']} — {record['title']} "
            f"({len(record['text'])} символов)"
        )

    print("\nГотово!")


if __name__ == "__main__":
    main()
