"""
data_preprocessing.py
Data loading, text cleaning, tokenization, technique -> 4-class mapping,
vocabulary and PyTorch Dataset / DataLoader for the propaganda detector.

Used by: baseline_tfidf.py, train.py, evaluate.py, inference.py.

Running this file directly performs a self-check and prints statistics.
"""

import ast
import json
import math
import os
import re
from collections import Counter

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

import config

# Words seen fewer times than this in the training split become <unk>
MIN_WORD_FREQ = 2

# ---------------------------------------------------------------------------
# Text cleaning and tokenization
# ---------------------------------------------------------------------------
URL_RE = re.compile(r"https?://\S+|www\.\S+")
HTML_RE = re.compile(r"<[^>]+>")
MENTION_RE = re.compile(r"@\w+")
APOSTROPHE_RE = re.compile(r"[’ʼ`‘]")
SPACES_RE = re.compile(r"\s+")

# Token = word (with apostrophes, Ukrainian and Russian letters are kept,
# including ы, э, ъ, ё), number, "!" / "?" or an emoji / symbol.
TOKEN_RE = re.compile(
    r"[^\W\d_]+(?:'[^\W\d_]+)*"
    r"|\d+"
    r"|[!?]"
    r"|[\U0001F1E6-\U0001F1FF\U0001F300-\U0001FAFF\u2600-\u27BF\u203C\u2049]"
)

# Word pattern used to match the hate lexicon inside spans (same as in eda.py)
LEXICON_WORD_RE = re.compile(r"[^\W\d_]+(?:['’ʼ`][^\W\d_]+)*")

NUM_TOKEN = "<num>"


def clean_text(text: str) -> str:
    """Remove URLs, HTML tags and @mentions, normalize apostrophes and spaces."""
    if not isinstance(text, str):
        return ""
    text = URL_RE.sub(" ", text)
    text = HTML_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = text.replace("#", " ")
    text = APOSTROPHE_RE.sub("'", text)
    text = SPACES_RE.sub(" ", text).strip().lower()
    return text


def tokenize(text: str) -> list:
    """Split a text into tokens; all numbers are replaced with <num>."""
    tokens = TOKEN_RE.findall(clean_text(text))
    return [NUM_TOKEN if t.isdigit() else t for t in tokens]


def _mask_keep_length(text: str) -> str:
    """
    The same cleaning as in clean_text(), but every replacement keeps the
    length of the text, so character positions stay valid for the original.
    """
    def blank(match):
        return " " * (match.end() - match.start())

    masked = URL_RE.sub(blank, text)
    masked = HTML_RE.sub(blank, masked)
    masked = MENTION_RE.sub(blank, masked)
    masked = masked.replace("#", " ")
    masked = APOSTROPHE_RE.sub("'", masked)
    return "".join(ch.lower() if len(ch.lower()) == 1 else ch for ch in masked)


def tokenize_with_offsets(text: str) -> list:
    """
    Same tokens as tokenize(), but each token comes with its character
    positions in the ORIGINAL text: [(token, start, end), ...].
    """
    if not isinstance(text, str):
        return []
    tokens = []
    for match in TOKEN_RE.finditer(_mask_keep_length(text)):
        token = match.group()
        tokens.append((NUM_TOKEN if token.isdigit() else token, match.start(), match.end()))
    return tokens


def stem_token(token: str) -> str:
    """
    Truncate a word to its first STEM_LENGTH letters (a crude stemmer that merges
    inflected forms of Ukrainian / Russian words). Numbers, emoji and "!" / "?"
    are left unchanged.
    """
    if config.STEM_LENGTH and token[:1].isalpha() and len(token) > config.STEM_LENGTH:
        return token[:config.STEM_LENGTH]
    return token


def tokenize_stems(text: str) -> list:
    """Tokens of a text after stemming (what the models actually see)."""
    return [stem_token(t) for t in tokenize(text)]


def preprocess_for_tfidf(text: str) -> str:
    """Cleaned and stemmed text as a string (input for TfidfVectorizer)."""
    return " ".join(tokenize_stems(text))


# ---------------------------------------------------------------------------
# Language detection (test.csv has no 'lang' column)
# ---------------------------------------------------------------------------
def detect_language(text: str) -> str:
    """
    Heuristic based on letters unique to Russian (ыэъё) or Ukrainian (іїєґ).
    In train, every post without such letters was Russian, so the fallback is 'ru'.
    """
    low = text.lower()
    ru = sum(low.count(ch) for ch in config.RU_ONLY_CHARS)
    uk = sum(low.count(ch) for ch in config.UK_ONLY_CHARS)
    return "uk" if uk > ru else "ru"


# ---------------------------------------------------------------------------
# Technique -> class mapping (variant B)
# ---------------------------------------------------------------------------
def load_hate_lexicon(path: str = config.HATE_LEXICON_PATH) -> list:
    """Read the lexicon file: one stem per line, '#' starts a comment."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Файл лексикону не знайдено: {path}. "
            "Створіть hate_lexicon.txt (див. eda.py)."
        )
    stems = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stem = line.split("#")[0].strip().lower()
            if stem:
                stems.append(stem)
    return stems


def has_hate_match(span_texts: list, lexicon: list) -> bool:
    """True if any word inside the spans starts with a lexicon stem."""
    for text in span_texts:
        for word in LEXICON_WORD_RE.findall(text.lower()):
            if any(word.startswith(stem) for stem in lexicon):
                return True
    return False


def map_techniques_to_class(techs: list, span_texts: list, lexicon: list) -> int:
    """
    The most severe level wins (none=0, white=1, gray=2, black=3):
      black: appeal_to_fear / fud, or loaded_language with hate lexicon match
      gray:  cherry_picking / bandwagon / cliche / whataboutism / straw_man,
             or loaded_language alone
      white: euphoria / glittering_generalities
      none:  no techniques
    """
    techs_set = set(techs)

    if techs_set & config.BLACK_TECHNIQUES:
        return config.LABEL_TO_ID["black"]
    if config.NEUTRAL_TECHNIQUE in techs_set and has_hate_match(span_texts, lexicon):
        return config.LABEL_TO_ID["black"]
    if techs_set & config.GRAY_TECHNIQUES:
        return config.LABEL_TO_ID["gray"]
    if techs_set & config.WHITE_TECHNIQUES:
        return config.LABEL_TO_ID["white"]
    if config.NEUTRAL_TECHNIQUE in techs_set:
        return config.LABEL_TO_ID["gray"]
    return config.LABEL_TO_ID["none"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def parse_spans(value) -> list:
    """Convert a spans cell (numpy array, list or string) to [(start, end)]."""
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        value = ast.literal_eval(value)
    return [(int(s), int(e)) for s, e in value]


def parse_techniques(value) -> list:
    """Convert a techniques cell to a plain list (None means no techniques)."""
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    return [str(t) for t in value]


def get_span_texts(content: str, spans: list) -> list:
    return [content[s:e] for s, e in spans]


def _add_labels(df: pd.DataFrame, lexicon: list) -> pd.DataFrame:
    df["label"] = [
        map_techniques_to_class(techs, get_span_texts(content, spans), lexicon)
        for content, techs, spans in zip(df["content"], df["techs"], df["spans"])
    ]
    return df


def load_train_data(lexicon: list) -> pd.DataFrame:
    """Columns: id, content, lang, techs, spans, label."""
    if not os.path.exists(config.TRAIN_PARQUET_PATH):
        raise FileNotFoundError(f"Файл не знайдено: {config.TRAIN_PARQUET_PATH}")

    raw = pd.read_parquet(config.TRAIN_PARQUET_PATH)
    df = pd.DataFrame({
        "id": raw["id"],
        "content": raw["content"].astype(str),
        "lang": raw["lang"],
        "techs": raw["techniques"].apply(parse_techniques),
        "spans": raw["trigger_words"].apply(parse_spans),
    })
    return _add_labels(df, lexicon)


def load_test_data(lexicon: list) -> pd.DataFrame:
    """
    Join test.csv (texts) with both solution.csv files (techniques, spans).
    Columns: id, content, Usage, lang, techs, spans, label.
    """
    test = pd.read_csv(config.TECH_TEST_CSV_PATH)
    tech = pd.read_csv(config.TECH_SOLUTION_CSV_PATH)
    span = pd.read_csv(config.SPAN_SOLUTION_CSV_PATH)

    merged = test.merge(tech, on="id", how="inner")
    merged = merged.merge(span[["id", "trigger_words"]], on="id", how="left")

    df = pd.DataFrame({
        "id": merged["id"],
        "content": merged["content"].astype(str),
        "Usage": merged["Usage"],
        "techs": merged[config.TECHNIQUES].apply(
            lambda row: [t for t in config.TECHNIQUES if row[t] == 1], axis=1
        ),
        "spans": merged["trigger_words"].apply(parse_spans),
    })
    df["lang"] = df["content"].apply(detect_language)
    return _add_labels(df, lexicon)


def split_train_val(df: pd.DataFrame):
    """Stratified train / validation split of the training data."""
    train_df, val_df = train_test_split(
        df,
        test_size=config.VAL_SIZE,
        random_state=config.SEED,
        stratify=df["label"],
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------
class Vocabulary:
    """Mapping between words and integer indices (0 = <pad>, 1 = <unk>)."""

    def __init__(self):
        self.word2idx = {
            config.PAD_TOKEN: config.PAD_IDX,
            config.UNK_TOKEN: config.UNK_IDX,
        }
        self.idx2word = {
            config.PAD_IDX: config.PAD_TOKEN,
            config.UNK_IDX: config.UNK_TOKEN,
        }

    def build_vocab(self, texts: list, max_size: int = config.MAX_VOCAB_SIZE,
                    min_freq: int = MIN_WORD_FREQ):
        counter = Counter()
        for text in texts:
            counter.update(tokenize_stems(text))

        free_slots = max_size - len(self.word2idx)
        for word, freq in counter.most_common(free_slots):
            if freq < min_freq:
                break
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word

    def encode(self, text: str, max_len: int = config.MAX_SEQUENCE_LENGTH) -> list:
        """Text -> list of indices, truncated to max_len (never empty)."""
        tokens = tokenize(text)[:max_len]
        if not tokens:
            return [config.UNK_IDX]
        return [self.word2idx.get(stem_token(t), config.UNK_IDX) for t in tokens]

    def save(self, filepath: str):
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump({"word2idx": self.word2idx}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, filepath: str):
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        vocab = cls()
        vocab.word2idx = data["word2idx"]
        vocab.idx2word = {int(idx): word for word, idx in vocab.word2idx.items()}
        return vocab

    def __len__(self):
        return len(self.word2idx)


# ---------------------------------------------------------------------------
# PyTorch Dataset / DataLoader
# ---------------------------------------------------------------------------
class PropagandaDataset(Dataset):
    """Pre-encoded texts with labels. Padding is done per batch in collate_batch."""

    def __init__(self, texts: list, labels: list, vocab: Vocabulary,
                 max_len: int = config.MAX_SEQUENCE_LENGTH):
        self.encoded = [vocab.encode(text, max_len) for text in texts]
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": torch.tensor(self.encoded[idx], dtype=torch.long),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def collate_batch(batch: list) -> dict:
    """Pad sequences to the longest one in the batch."""
    input_ids = pad_sequence(
        [item["input_ids"] for item in batch],
        batch_first=True,
        padding_value=config.PAD_IDX,
    )
    labels = torch.stack([item["label"] for item in batch])
    return {"input_ids": input_ids, "label": labels}


def make_dataloader(texts: list, labels: list, vocab: Vocabulary,
                    batch_size: int = config.BATCH_SIZE, shuffle: bool = False) -> DataLoader:
    dataset = PropagandaDataset(texts, labels, vocab)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      collate_fn=collate_batch)


def compute_class_weights(labels: list) -> torch.Tensor:
    """Inverse-frequency weights: n_samples / (n_classes * class_count)."""
    counts = Counter(labels)
    total = len(labels)
    weights = [
        total / (config.NUM_CLASSES * max(counts.get(i, 0), 1))
        for i in range(config.NUM_CLASSES)
    ]
    return torch.tensor(weights, dtype=torch.float)


# ---------------------------------------------------------------------------
# Self-check
# ---------------------------------------------------------------------------
def _print_distribution(title: str, labels: pd.Series):
    counts = labels.value_counts().reindex(range(config.NUM_CLASSES), fill_value=0)
    print(f"\n{title}")
    for class_id, count in counts.items():
        share = count / counts.sum() * 100
        print(f"  {config.ID_TO_SHORT_LABEL[class_id]:<9} {count:>5}  ({share:.1f}%)")


def _unk_rate(texts: list, vocab: Vocabulary) -> float:
    total, unk = 0, 0
    for text in texts:
        ids = vocab.encode(text, max_len=10 ** 6)
        total += len(ids)
        unk += sum(1 for i in ids if i == config.UNK_IDX)
    return unk / max(total, 1) * 100


def main():
    lexicon = load_hate_lexicon()
    print(f"Лексикон: {len(lexicon)} основ")

    train_full = load_train_data(lexicon)
    test_df = load_test_data(lexicon)
    print(f"Train: {len(train_full)} постів, Test: {len(test_df)} постів")

    _print_distribution("Train (весь), 4 класи:", train_full["label"])
    _print_distribution("Test, 4 класи:", test_df["label"])

    train_df, val_df = split_train_val(train_full)
    print(f"\nРозбиття: train={len(train_df)}, val={len(val_df)}")
    _print_distribution("Train (після розбиття):", train_df["label"])
    _print_distribution("Val:", val_df["label"])

    print("\nМова в тесті (за евристикою):")
    print(test_df["lang"].value_counts().to_string())

    # Tokenization example
    sample = train_full.loc[0, "content"]
    print("\nПриклад тексту:")
    print(sample[:200].replace("\n", " "))
    print("Токени:", tokenize(sample)[:20])
    print("Основи:", tokenize_stems(sample)[:20])

    # Vocabulary is built on the training split only
    vocab = Vocabulary()
    vocab.build_vocab(train_df["content"].tolist())
    vocab.save(config.VOCAB_SAVE_PATH)
    print(f"\nСловник: {len(vocab)} слів, збережено в {config.VOCAB_SAVE_PATH}")
    print(f"Частка <unk>: train {_unk_rate(train_df['content'].tolist(), vocab):.1f}%, "
          f"val {_unk_rate(val_df['content'].tolist(), vocab):.1f}%, "
          f"test {_unk_rate(test_df['content'].tolist(), vocab):.1f}%")

    # Class weights and one batch
    weights = compute_class_weights(train_df["label"].tolist())
    print("\nВаги класів:",
          {config.ID_TO_SHORT_LABEL[i]: round(float(w), 3) for i, w in enumerate(weights)})

    loader = make_dataloader(train_df["content"].tolist(), train_df["label"].tolist(),
                             vocab, shuffle=True)
    batch = next(iter(loader))
    print("Форма батча input_ids:", tuple(batch["input_ids"].shape),
          "| мітки:", batch["label"][:8].tolist())


if __name__ == "__main__":
    main()
