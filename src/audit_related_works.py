
import csv
import re

from collections import defaultdict
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path


# ============================================================
# ПУТИ
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Ищем файл в нескольких ожидаемых местах.
INPUT_CANDIDATES = [
    REPORTS_DIR / "work_split.csv",
    DATA_DIR / "work_split.csv",
    PROJECT_ROOT / "work_split.csv",
]

OUTPUT_PATH = REPORTS_DIR / "related_work_candidates.csv"


def find_input_file():
    for path in INPUT_CANDIDATES:
        if path.exists():
            return path

    searched = "\n".join(
        f"  - {path}" for path in INPUT_CANDIDATES
    )

    raise FileNotFoundError(
        "Не найден work_split.csv.\n"
        "Проверены следующие расположения:\n"
        f"{searched}"
    )


# ============================================================
# ПОИСК ОБОЗНАЧЕНИЙ ТОМА, ЧАСТИ, КНИГИ
# ============================================================

VOLUME_PATTERN = re.compile(
    r"\b(?:"
    r"том(?:а|е|ом)?|т\.|"
    r"часть|части|ч\.|"
    r"книга|кн\.|"
    r"выпуск|вып\.|"
    r"volume|vol\.?"
    r")\s*"
    r"(?:(?:№|no\.?)\s*)?"
    r"(?:"
    r"\d+|"
    r"[ivxlcdm]+|"
    r"перв(?:ый|ая|ое|ую)|"
    r"втор(?:ой|ая|ое|ую)|"
    r"трет(?:ий|ья|ье)|"
    r"четверт(?:ый|ая|ое|ую)"
    r")\b",
    re.IGNORECASE,
)

SIMILARITY_THRESHOLD = 0.84


# ============================================================
# НОРМАЛИЗАЦИЯ НАЗВАНИЙ
# ============================================================

def normalize_title(title):
    """
    Удаляет обозначения томов и частей,
    приводит название к единому виду.
    """

    title = title.lower().replace("ё", "е")

    title = VOLUME_PATTERN.sub(" ", title)

    title = re.sub(
        r"[^\w\s]",
        " ",
        title,
        flags=re.UNICODE,
    )

    title = re.sub(r"\s+", " ", title).strip()

    return title


def normalize_plain_title(title):
    """
    Нормализация без удаления обозначений томов.
    Используется для сравнения оригинальных названий.
    """

    title = title.lower().replace("ё", "е")

    title = re.sub(
        r"[^\w\s]",
        " ",
        title,
        flags=re.UNICODE,
    )

    title = re.sub(r"\s+", " ", title).strip()

    return title


# ============================================================
# ЧТЕНИЕ ДАННЫХ
# ============================================================

def read_work_split():
    input_path = find_input_file()

    print(f"Используем файл: {input_path}")

    with open(
        input_path,
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    required_columns = {
        "work_id",
        "author",
        "title",
        "split",
    }

    if not rows:
        raise ValueError("work_split.csv пуст.")

    missing = required_columns - set(rows[0].keys())

    if missing:
        raise ValueError(
            f"В work_split.csv отсутствуют столбцы: {missing}"
        )

    return rows


# ============================================================
# ФОРМИРОВАНИЕ РЕЗУЛЬТАТОВ
# ============================================================

def make_pair(left, right, reason, similarity):
    return {
        "author": left["author"],

        "title_1": left["title"],
        "split_1": left["split"],
        "work_id_1": left["work_id"],

        "title_2": right["title"],
        "split_2": right["split"],
        "work_id_2": right["work_id"],

        "reason": reason,
        "similarity": round(similarity, 4),

        "cross_split": left["split"] != right["split"],
    }


def add_candidate(
    candidates,
    seen_pairs,
    left,
    right,
    reason,
    similarity,
):
    pair_key = tuple(sorted([
        left["work_id"],
        right["work_id"],
    ]))

    if pair_key in seen_pairs:
        return

    seen_pairs.add(pair_key)

    candidates.append(
        make_pair(
            left,
            right,
            reason,
            similarity,
        )
    )


# ============================================================
# ПОИСК СВЯЗАННЫХ ПРОИЗВЕДЕНИЙ
# ============================================================

def find_candidates(rows):
    by_author = defaultdict(list)

    for row in rows:
        row["_plain_title"] = normalize_plain_title(
            row["title"]
        )

        row["_base_title"] = normalize_title(
            row["title"]
        )

        row["_has_volume_marker"] = bool(
            VOLUME_PATTERN.search(row["title"])
        )

        by_author[row["author"]].append(row)

    candidates = []
    seen_pairs = set()

    for author, works in by_author.items():

        # ----------------------------------------------------
        # 1. Поиск томов и частей одного произведения
        # ----------------------------------------------------

        base_groups = defaultdict(list)

        for work in works:
            key = work["_base_title"]

            if key:
                base_groups[key].append(work)

        for base_title, group in base_groups.items():

            if len(group) < 2:
                continue

            has_volume_marker = any(
                work["_has_volume_marker"]
                for work in group
            )

            if not has_volume_marker:
                continue

            for left, right in combinations(group, 2):

                add_candidate(
                    candidates,
                    seen_pairs,
                    left,
                    right,
                    "Совпадает название после удаления номера тома/части",
                    1.0,
                )

        # ----------------------------------------------------
        # 2. Совпадающие названия
        # ----------------------------------------------------

        exact_groups = defaultdict(list)

        for work in works:
            key = work["_plain_title"]

            if key:
                exact_groups[key].append(work)

        for title, group in exact_groups.items():

            if len(group) < 2:
                continue

            for left, right in combinations(group, 2):

                add_candidate(
                    candidates,
                    seen_pairs,
                    left,
                    right,
                    "Совпадают нормализованные названия",
                    1.0,
                )

        # ----------------------------------------------------
        # 3. Похожие названия
        # ----------------------------------------------------

        for left, right in combinations(works, 2):

            left_title = left["_plain_title"]
            right_title = right["_plain_title"]

            if not left_title or not right_title:
                continue

            similarity = SequenceMatcher(
                None,
                left_title,
                right_title,
            ).ratio()

            if similarity < SIMILARITY_THRESHOLD:
                continue

            left_tokens = set(left_title.split())
            right_tokens = set(right_title.split())

            token_overlap = (
                len(left_tokens & right_tokens)
                / max(
                    1,
                    min(
                        len(left_tokens),
                        len(right_tokens),
                    ),
                )
            )

            shorter = min(
                left_title,
                right_title,
                key=len,
            )

            longer = max(
                left_title,
                right_title,
                key=len,
            )

            is_prefix = (
                len(shorter) >= 6
                and longer.startswith(shorter)
            )

            if token_overlap < 0.5 and not is_prefix:
                continue

            add_candidate(
                candidates,
                seen_pairs,
                left,
                right,
                "Похожие названия — требуется ручная проверка",
                similarity,
            )

    candidates.sort(
        key=lambda item: (
            not item["cross_split"],
            item["author"],
            item["title_1"],
            item["title_2"],
        )
    )

    return candidates


# ============================================================
# СОХРАНЕНИЕ ОТЧЁТА
# ============================================================

def save_candidates(candidates):
    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fields = [
        "author",
        "title_1",
        "split_1",
        "work_id_1",
        "title_2",
        "split_2",
        "work_id_2",
        "reason",
        "similarity",
        "cross_split",
    ]

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(candidates)


# ============================================================
# MAIN
# ============================================================

def main():
    print("[1/4] Загружаем разделение произведений...")

    rows = read_work_split()

    print(f"Произведений: {len(rows)}")

    print("\n[2/4] Ищем связанные произведения...")

    candidates = find_candidates(rows)

    cross_split = [
        item
        for item in candidates
        if item["cross_split"]
    ]

    print(f"Найдено пар-кандидатов: {len(candidates)}")
    print(f"Из них в разных выборках: {len(cross_split)}")

    print("\n[3/4] Сохраняем отчёт...")

    save_candidates(candidates)

    print("\n[4/4] РЕЗУЛЬТАТЫ")
    print("=" * 70)

    if not candidates:
        print("Подозрительных пар не обнаружено.")

    else:
        for index, item in enumerate(candidates, start=1):

            marker = (
                "!!! CROSS-SPLIT"
                if item["cross_split"]
                else "В одной выборке"
            )

            print(f"\n{index}. {marker}")

            print(f"Автор: {item['author']}")

            print(
                f"  1. {item['title_1']} "
                f"[{item['split_1']}]"
            )

            print(
                f"  2. {item['title_2']} "
                f"[{item['split_2']}]"
            )

            print(f"Причина: {item['reason']}")
            print(f"Сходство: {item['similarity']}")

    print("\n" + "=" * 70)
    print(f"Отчёт: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
