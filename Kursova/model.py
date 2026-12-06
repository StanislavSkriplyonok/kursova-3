"""
model.py
Recurrent neural networks for 4-class propaganda detection:
  - lstm:             unidirectional LSTM
  - bilstm:           bidirectional LSTM
  - bilstm_attention: bidirectional LSTM + attention (main model, explainable)

All three share one implementation and the same hyperparameters, so the
comparison between them is fair. Padding is handled with
pack_padded_sequence, so the LSTM never reads <pad> tokens.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

import config


class Attention(nn.Module):
    """
    attention: one importance weight per token.
    The weights are a probability distribution over real (non-pad) tokens.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, rnn_outputs: torch.Tensor, mask: torch.Tensor):
        """
        rnn_outputs: [batch_size, seq_len, hidden_dim]
        mask:        [batch_size, seq_len] (1 for real tokens, 0 for padding)
        """
        energy = self.projection(rnn_outputs).squeeze(-1)  # [batch, seq_len]
        energy = energy.masked_fill(mask == 0, -1e9)

        attention_weights = F.softmax(energy, dim=1)  # [batch, seq_len]

        # Weighted sum of the token representations
        context_vector = torch.bmm(
            attention_weights.unsqueeze(1),  # [batch, 1, seq_len]
            rnn_outputs,                     # [batch, seq_len, hidden_dim]
        ).squeeze(1)                         # [batch, hidden_dim]

        return context_vector, attention_weights


class PropagandaLSTM(nn.Module):
    """
    Embedding -> (Bi)LSTM -> [attention | last hidden state] -> classifier.

    Without attention the sentence vector is the final hidden state of the
    last LSTM layer (for a BiLSTM: forward and backward states concatenated).
    """

    def __init__(
        self,
        vocab_size: int,
        bidirectional: bool,
        use_attention: bool,
        embedding_dim: int = config.EMBEDDING_DIM,
        hidden_dim: int = config.HIDDEN_DIM,
        num_classes: int = config.NUM_CLASSES,
        num_layers: int = config.NUM_LAYERS,
        dropout: float = config.DROPOUT,
        pad_idx: int = config.PAD_IDX,
    ):
        super().__init__()
        self.bidirectional = bidirectional
        self.use_attention = use_attention
        self.pad_idx = pad_idx

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_idx,
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=bidirectional,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # The hidden state doubles for a bidirectional LSTM
        actual_hidden_dim = hidden_dim * 2 if bidirectional else hidden_dim

        self.attention = Attention(actual_hidden_dim) if use_attention else None
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(actual_hidden_dim, num_classes)

    def forward(self, input_ids: torch.Tensor):
        """
        input_ids: [batch_size, seq_len]
        Returns (logits [batch, num_classes], attention_weights [batch, seq_len]).
        attention_weights is None for models without attention.
        """
        mask = (input_ids != self.pad_idx).long()
        lengths = mask.sum(dim=1).clamp(min=1).cpu()

        embedded = self.dropout(self.embedding(input_ids))

        # Pack the sequences so the LSTM ignores the padding
        packed = pack_padded_sequence(
            embedded, lengths, batch_first=True, enforce_sorted=False
        )
        packed_outputs, (h_n, _) = self.lstm(packed)

        if self.use_attention:
            rnn_outputs, _ = pad_packed_sequence(
                packed_outputs, batch_first=True, total_length=input_ids.size(1)
            )
            sentence_vector, attention_weights = self.attention(rnn_outputs, mask)
        else:
            if self.bidirectional:
                # Last layer: forward state (h_n[-2]) and backward state (h_n[-1])
                sentence_vector = torch.cat((h_n[-2], h_n[-1]), dim=1)
            else:
                sentence_vector = h_n[-1]
            attention_weights = None

        logits = self.classifier(self.dropout(sentence_vector))
        return logits, attention_weights


# Architecture settings of the three neural models
MODEL_SETTINGS = {
    "lstm": {"bidirectional": False, "use_attention": False},
    "bilstm": {"bidirectional": True, "use_attention": False},
    "bilstm_attention": {"bidirectional": True, "use_attention": True},
}


def build_model(model_name: str, vocab_size: int) -> PropagandaLSTM:
    """Create one of the neural models by its name from config.NEURAL_MODEL_NAMES."""
    if model_name not in MODEL_SETTINGS:
        raise ValueError(
            f"Невідома модель: {model_name}. Доступні: {list(MODEL_SETTINGS)}"
        )
    return PropagandaLSTM(vocab_size=vocab_size, **MODEL_SETTINGS[model_name])


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Self-check
# ---------------------------------------------------------------------------
def main():
    torch.manual_seed(config.SEED)
    vocab_size = 1000

    # Two sequences of different length, padded to length 6
    batch = torch.tensor([
        [5, 6, 7, 8, 9, 10],
        [11, 12, 13, 0, 0, 0],
    ])

    for name in config.NEURAL_MODEL_NAMES:
        model = build_model(name, vocab_size)
        model.eval()

        with torch.no_grad():
            logits, weights = model(batch)

            # The same sequence with extra padding must give the same logits
            short_logits, _ = model(torch.tensor([[11, 12, 13]]))
            same = torch.allclose(logits[1], short_logits[0], atol=1e-5)

        print("=" * 60)
        print(f"{config.MODEL_DISPLAY_NAMES[name]} ({name})")
        print("=" * 60)
        print("Параметрів:", count_parameters(model))
        print("Форма logits:", tuple(logits.shape))
        print("Padding не впливає на результат:", same)

        if weights is None:
            print("Ваги уваги: немає (модель без attention)")
        else:
            print("Форма ваг уваги:", tuple(weights.shape))
            print("Сума ваг по рядках:", [round(float(s), 4) for s in weights.sum(dim=1)])
            print("Ваги на padding (2-й рядок):", [round(float(w), 4) for w in weights[1, 3:]])
        print()


if __name__ == "__main__":
    main()
