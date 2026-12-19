
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset


class CharacterDataset(Dataset):
    def __init__(
        self,
        csv_path: Path,
        vocab_path: Path,
        labels_path: Path,
        max_length: int = 1500,
    ):
        self.max_length = max_length

        with open(vocab_path, "r", encoding="utf-8") as file:
            vocab = json.load(file)

        with open(labels_path, "r", encoding="utf-8") as file:
            self.label_to_idx = json.load(file)

        self.char_to_idx = vocab["char_to_idx"]

        self.pad_idx = self.char_to_idx["<PAD>"]
        self.unk_idx = self.char_to_idx["<UNK>"]

        self.inputs = []
        self.labels = []

        with open(
            csv_path,
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as file:
            reader = csv.DictReader(file)

            for row in reader:
                text = row["text"]
                author = row["author"]

                if author not in self.label_to_idx:
                    raise ValueError(f"Неизвестный автор: {author}")

                # Преобразуем каждый символ в его индекс.
                encoded = [
                    self.char_to_idx.get(char, self.unk_idx)
                    for char in text[:self.max_length]
                ]

                # Дополняем последовательность до одинаковой длины.
                encoded += [
                    self.pad_idx
                ] * (self.max_length - len(encoded))

                self.inputs.append(encoded)
                self.labels.append(self.label_to_idx[author])

        self.inputs = torch.tensor(
            self.inputs,
            dtype=torch.long,
        )

        self.labels = torch.tensor(
            self.labels,
            dtype=torch.long,
        )

        print(
            f"Загружено {len(self.labels)} фрагментов "
            f"из {csv_path.name}",
            flush=True,
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.inputs[index], self.labels[index]
