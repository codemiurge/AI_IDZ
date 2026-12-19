
import torch.nn as nn


class CharCNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embedding_dim: int = 24,
    ):
        super().__init__()

        # Преобразование индексов символов в векторы.
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0,
        )

        # Свёрточная часть нейросети.
        self.features = nn.Sequential(

            # Первый свёрточный блок.
            nn.Conv1d(
                embedding_dim,
                48,
                kernel_size=7,
                padding=3,
            ),
            nn.BatchNorm1d(48),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3),

            # Второй свёрточный блок.
            nn.Conv1d(
                48,
                96,
                kernel_size=5,
                padding=2,
            ),
            nn.BatchNorm1d(96),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3),

            # Третий свёрточный блок.
            nn.Conv1d(
                96,
                96,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm1d(96),
            nn.ReLU(),

            # Сводим всю последовательность к одному вектору.
            nn.AdaptiveMaxPool1d(1),
        )

        # Классификатор.
        self.classifier = nn.Sequential(
            nn.Dropout(0.35),

            nn.Linear(96, 64),
            nn.ReLU(),

            nn.Dropout(0.25),

            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        # x: [batch_size, sequence_length]

        x = self.embedding(x)

        # Conv1D ожидает формат:
        # [batch_size, channels, sequence_length]
        x = x.transpose(1, 2)

        x = self.features(x)

        # Убираем последнюю размерность.
        x = x.squeeze(-1)

        return self.classifier(x)
