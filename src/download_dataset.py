
from pathlib import Path

from ruts.datasets import RussianLiterature


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "RusLit"


def main():
    DATA_DIR.parent.mkdir(parents=True, exist_ok=True)

    print("Загружаем оригинальный корпус RusLit...")
    print(f"Путь: {DATA_DIR}")

    dataset = RussianLiterature(data_dir=DATA_DIR)

    # Скачивание и распаковка оригинального архива
    dataset.download(force=True)

    # Проверяем целостность
    if dataset.check_data():
        print("\nКорпус успешно загружен!")
        print("Проверка целостности пройдена.")


if __name__ == "__main__":
    main()
