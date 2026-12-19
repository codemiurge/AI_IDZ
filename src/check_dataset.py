
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "RusLit"
    / "russian_literature"
)

GENRES = ["prose", "poems", "publicism"]


def log(message):
    print(message, flush=True)


def main():
    log("[1/4] Проверяем путь к датасету...")

    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Датасет не найден: {DATA_DIR}")

    log(f"Датасет найден: {DATA_DIR}")

    log("\n[2/4] Считаем произведения...")

    for genre in GENRES:
        genre_dir = DATA_DIR / genre

        if not genre_dir.exists():
            log(f"{genre}: папка отсутствует")
            continue

        author_counts = Counter()

        for author_dir in genre_dir.iterdir():
            if author_dir.is_dir():
                count = sum(
                    1 for file in author_dir.iterdir()
                    if file.is_file() and file.suffix.lower() == ".txt"
                )
                author_counts[author_dir.name] = count

        log(f"\n=== {genre.upper()} ===")

        for author, count in sorted(author_counts.items()):
            log(f"{author}: {count}")

        log(f"Всего: {sum(author_counts.values())}")

    log("\n[3/4] Проверяем чтение одного произведения...")

    files = list((DATA_DIR / "prose").glob("*/*.txt"))

    if not files:
        log("Текстовые файлы не найдены!")
        return

    file = files[0]

    log(f"Файл: {file.name}")
    log(f"Автор: {file.parent.name}")
    log("Читаем содержимое...")

    content = file.read_text(encoding="utf-8-sig")

    log(f"Успешно прочитано: {len(content)} символов")
    log(f"Начало текста: {content[:300]}")

    log("\n[4/4] Проверка завершена!")


if __name__ == "__main__":
    main()
