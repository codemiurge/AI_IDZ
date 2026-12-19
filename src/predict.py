"""Загрузка обученных моделей и определение автора литературного текста."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch

from .model import CharCNN


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"

CHUNK_SIZE = 1500
MIN_WINDOW_CHARS = 1200
MAX_FRAGMENTS = 30


class AuthorPredictor:
    """Ленивая загрузка CharCNN и TF-IDF + LinearSVC."""

    def __init__(self) -> None:
        self.charcnn_path = MODEL_DIR / "charcnn_best.pt"
        self.svm_path = MODEL_DIR / "tfidf_svm.joblib"

        self._charcnn: CharCNN | None = None
        self._charcnn_classes: list[str] | None = None
        self._char_to_idx: dict[str, int] | None = None
        self._charcnn_max_length: int | None = None

        self._vectorizer: Any | None = None
        self._classifier: Any | None = None

        torch.set_num_threads(4)

    @staticmethod
    def _prepare_text(text: str) -> str:
        return text.replace("\r\n", "\n").replace("\r", "\n").strip()

    @staticmethod
    def _split_into_fragments(text: str) -> list[dict[str, Any]]:
        """Делит длинный текст на окна до 1500 символов.

        Если в конце остаётся слишком короткий участок, последнее окно
        сдвигается назад. Это сохраняет хвост текста и не создаёт отдельный
        фрагмент, сильно отличающийся по длине от обучающих.
        """
        fragments: list[dict[str, Any]] = []
        start = 0
        text_length = len(text)

        while start < text_length and len(fragments) < MAX_FRAGMENTS:
            end = min(start + CHUNK_SIZE, text_length)

            if end == text_length and end - start < MIN_WINDOW_CHARS and fragments:
                start = max(0, text_length - CHUNK_SIZE)
                end = text_length
                if start <= fragments[-1]["start"]:
                    break

            fragment = text[start:end]
            if not fragment:
                break

            fragments.append({
                "number": len(fragments) + 1,
                "start": start,
                "end": end,
                "text": fragment,
            })

            if end == text_length:
                break
            start = end

        return fragments

    def _load_charcnn(self) -> None:
        if self._charcnn is not None:
            return
        if not self.charcnn_path.exists():
            raise FileNotFoundError(f"Не найдена модель CharCNN: {self.charcnn_path}")

        try:
            checkpoint = torch.load(
                self.charcnn_path,
                map_location="cpu",
                weights_only=False,
            )
        except TypeError:
            checkpoint = torch.load(self.charcnn_path, map_location="cpu")

        required_keys = {
            "model_state_dict", "vocab_size", "num_classes", "embedding_dim",
            "max_length", "classes", "char_to_idx",
        }
        missing_keys = required_keys.difference(checkpoint.keys())
        if missing_keys:
            raise ValueError(
                "В checkpoint CharCNN отсутствуют поля: "
                + ", ".join(sorted(missing_keys))
            )

        model = CharCNN(
            vocab_size=int(checkpoint["vocab_size"]),
            num_classes=int(checkpoint["num_classes"]),
            embedding_dim=int(checkpoint["embedding_dim"]),
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to("cpu")
        model.eval()

        self._charcnn = model
        self._charcnn_classes = [str(author) for author in checkpoint["classes"]]
        self._char_to_idx = {
            str(char): int(index)
            for char, index in checkpoint["char_to_idx"].items()
        }
        self._charcnn_max_length = int(checkpoint["max_length"])

    def _load_svm(self) -> None:
        if self._vectorizer is not None and self._classifier is not None:
            return
        if not self.svm_path.exists():
            raise FileNotFoundError(
                f"Не найдена модель TF-IDF + LinearSVC: {self.svm_path}"
            )

        bundle = joblib.load(self.svm_path)
        required_keys = {"vectorizer", "classifier"}
        missing_keys = required_keys.difference(bundle.keys())
        if missing_keys:
            raise ValueError(
                "В файле TF-IDF + LinearSVC отсутствуют поля: "
                + ", ".join(sorted(missing_keys))
            )

        self._vectorizer = bundle["vectorizer"]
        self._classifier = bundle["classifier"]

    def _predict_charcnn(
        self,
        fragments: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        self._load_charcnn()
        assert self._charcnn is not None
        assert self._charcnn_classes is not None
        assert self._char_to_idx is not None
        assert self._charcnn_max_length is not None

        encoded_fragments: list[list[int]] = []
        fragment_weights: list[int] = []

        for item in fragments:
            indices = [
                self._char_to_idx.get(character, self._char_to_idx.get("<UNK>", 1))
                for character in item["text"][: self._charcnn_max_length]
            ]
            if len(indices) < self._charcnn_max_length:
                indices.extend([0] * (self._charcnn_max_length - len(indices)))
            encoded_fragments.append(indices)
            fragment_weights.append(len(item["text"]))

        inputs = torch.tensor(encoded_fragments, dtype=torch.long)
        with torch.inference_mode():
            logits = self._charcnn(inputs)
            probabilities = torch.softmax(logits, dim=1).cpu().numpy()

        mean_probabilities = np.average(
            probabilities,
            axis=0,
            weights=np.asarray(fragment_weights, dtype=np.float64),
        )
        class_order = np.argsort(mean_probabilities)[::-1]

        ranking = [
            {
                "author": self._charcnn_classes[int(index)],
                "score": float(mean_probabilities[int(index)]),
            }
            for index in class_order
        ]

        fragment_results: list[dict[str, Any]] = []
        for item, row in zip(fragments, probabilities):
            best_index = int(np.argmax(row))
            fragment_results.append({
                "window": item["number"],
                "range": f"{item['start'] + 1}–{item['end']}",
                "author": self._charcnn_classes[best_index],
                "score": float(row[best_index]),
            })

        return ranking, fragment_results

    def _get_svm_feature_contributions(
        self,
        fragments: list[dict[str, Any]],
        target_author: str,
    ) -> list[dict[str, Any]]:
        """Положительные вклады активных n-грамм в оценку выбранного класса."""
        assert self._vectorizer is not None
        assert self._classifier is not None

        classes = [str(value) for value in self._classifier.classes_]
        class_index = classes.index(target_author)
        coefficients = self._classifier.coef_[class_index]
        feature_names = self._vectorizer.get_feature_names_out()

        total_weight = sum(len(item["text"]) for item in fragments)
        accumulated: dict[int, float] = defaultdict(float)

        for item in fragments:
            matrix = self._vectorizer.transform([item["text"]])
            row = matrix.getrow(0)
            if row.nnz == 0:
                continue

            contributions = row.data * coefficients[row.indices]
            weight = len(item["text"]) / total_weight
            for feature_index, contribution in zip(row.indices, contributions):
                accumulated[int(feature_index)] += float(contribution) * weight

        positive = sorted(
            ((index, value) for index, value in accumulated.items() if value > 0),
            key=lambda item: item[1],
            reverse=True,
        )[:12]

        return [
            {
                "feature": str(feature_names[index]).replace("\n", "↵"),
                "contribution": float(value),
            }
            for index, value in positive
        ]

    def _predict_svm(
        self,
        fragments: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        self._load_svm()
        assert self._vectorizer is not None
        assert self._classifier is not None

        texts = [item["text"] for item in fragments]
        features = self._vectorizer.transform(texts)
        if features.nnz == 0:
            raise ValueError("В тексте не найдены символьные признаки, подходящие модели.")

        decision_scores = np.asarray(self._classifier.decision_function(features))
        classes = [str(author) for author in self._classifier.classes_]

        if decision_scores.ndim == 1:
            if len(classes) == 2:
                decision_scores = np.column_stack((-decision_scores, decision_scores))
            else:
                decision_scores = decision_scores.reshape(1, -1)

        weights = np.asarray([len(text) for text in texts], dtype=np.float64)
        mean_scores = np.average(decision_scores, axis=0, weights=weights)
        class_order = np.argsort(mean_scores)[::-1]

        ranking = [
            {"author": classes[int(index)], "score": float(mean_scores[int(index)])}
            for index in class_order
        ]

        fragment_results: list[dict[str, Any]] = []
        for item, row in zip(fragments, decision_scores):
            best_index = int(np.argmax(row))
            fragment_results.append({
                "window": item["number"],
                "range": f"{item['start'] + 1}–{item['end']}",
                "author": classes[best_index],
                "score": float(row[best_index]),
            })

        contributions = self._get_svm_feature_contributions(
            fragments,
            ranking[0]["author"],
        )
        return ranking, fragment_results, contributions

    def predict(self, text: str, model_name: str) -> dict[str, Any]:
        prepared_text = self._prepare_text(text)
        if not prepared_text:
            raise ValueError("Введите текст для анализа.")

        fragments = self._split_into_fragments(prepared_text)
        if not fragments:
            raise ValueError("Не удалось сформировать фрагменты для анализа.")

        contributions: list[dict[str, Any]] = []
        if model_name == "CharCNN":
            ranking, fragment_results = self._predict_charcnn(fragments)
            score_type = "softmax"
        elif model_name == "TF-IDF + LinearSVC":
            ranking, fragment_results, contributions = self._predict_svm(fragments)
            score_type = "decision_score"
        else:
            raise ValueError(f"Неизвестная модель: {model_name}")

        characters_covered = max(item["end"] for item in fragments)
        return {
            "model": model_name,
            "score_type": score_type,
            "ranking": ranking,
            "fragment_predictions": fragment_results,
            "feature_contributions": contributions,
            "fragments_count": len(fragments),
            "characters_total": len(prepared_text),
            "characters_used": min(characters_covered, len(prepared_text)),
            "characters_ignored": max(0, len(prepared_text) - characters_covered),
        }
