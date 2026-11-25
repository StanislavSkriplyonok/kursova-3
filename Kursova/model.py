"""
model.py
Модуль архітектури рекурентної нейронної мережі (BiLSTM)
з механізмом уваги (Attention) для пояснюваного виявлення пропаганди.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import config

class Attention(nn.Module):
    """
    Шар механізму уваги (Self-Attention / Bahdanau-style attention).
    Обчислює вагові коефіцієнти важливості кожного слова у реченні.
    """
    def __init__(self, hidden_dim: int):
        super(Attention, self).__init__()
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, rnn_outputs: torch.Tensor, mask: torch.Tensor = None):
        """
        rnn_outputs: [batch_size, seq_len, hidden_dim]
        mask: [batch_size, seq_len] (1 для реальних слів, 0 для padding)
        """
        # [batch_size, seq_len, 1]
        energy = self.projection(rnn_outputs)
        weights = energy.squeeze(-1)  # [batch_size, seq_len]

        if mask is not None:
            weights = weights.masked_fill(mask == 0, -1e9)

        # Розрахунок ймовірнісного розподілу ваг уваги через Softmax
        attention_weights = F.softmax(weights, dim=1)  # [batch_size, seq_len]

        # Зважена сума контекстних векторів
        context_vector = torch.bmm(
            attention_weights.unsqueeze(1),  # [batch_size, 1, seq_len]
            rnn_outputs                       # [batch_size, seq_len, hidden_dim]
        ).squeeze(1)  # [batch_size, hidden_dim]

        return context_vector, attention_weights

class PropagandaBiLSTM(nn.Module):
    """
    Рекурентна нейронна мережа BiLSTM + Attention для класифікації
    на 3 типи пропаганди (Біла, Сіра, Чорна) з вилученням пояснень.
    """
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = config.EMBEDDING_DIM,
        hidden_dim: int = config.HIDDEN_DIM,
        num_classes: int = config.NUM_CLASSES,
        num_layers: int = config.NUM_LAYERS,
        bidirectional: bool = config.BIDIRECTIONAL,
        dropout: float = config.DROPOUT,
        pad_idx: int = 0
    ):
        super(PropagandaBiLSTM, self).__init__()
        
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_idx
        )
        
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=bidirectional,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        # Якщо BiLSTM, розмірність прихованого стану подвоюється
        actual_hidden_dim = hidden_dim * 2 if bidirectional else hidden_dim
        
        self.attention = Attention(actual_hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(actual_hidden_dim, num_classes)

    def forward(self, input_ids: torch.Tensor):
        """
        Прямий прохід мережі.
        Повертає логіти класів та ваги уваги для кожного токена.
        """
        # Створення маски для ігнорування <pad> токенів
        mask = (input_ids != 0).long()

        # [batch_size, seq_len, embed_dim]
        embedded = self.dropout(self.embedding(input_ids))

        # rnn_outputs: [batch_size, seq_len, actual_hidden_dim]
        rnn_outputs, _ = self.lstm(embedded)

        # Отримання вектору контексту та коефіцієнтів уваги для слів
        context_vector, attention_weights = self.attention(rnn_outputs, mask)

        # Класифікація на 3 типи пропаганди
        out = self.dropout(context_vector)
        logits = self.classifier(out)

        return logits, attention_weights