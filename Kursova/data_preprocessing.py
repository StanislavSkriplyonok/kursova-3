"""
data_preprocessing.py
Модуль для завантаження, очищення, токенізації українських текстів,
побудови словника та формування PyTorch Dataset / DataLoader.
"""

import os
import re
import json
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import config

def clean_text_ua(text: str) -> str:
    """
    Очищення українського тексту: видалення URL-посилань, спецсимволів
    та нормалізація пробілів.
    """
    if not isinstance(text, str):
        return ""
    
    # Видалення URL-адрес
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    # Видалення HTML-тегів
    text = re.sub(r"<.*?>", " ", text)
    # Видалення згадок користувачів та хештегів телеграму/твіттеру
    text = re.sub(r"[@#]\w+", " ", text)
    # Залишаємо українські та латинські літери, цифри та базову пунктуацію
    text = re.sub(r"[^а-яА-ЯіІїЇєЄґҐa-zA-Z0-9\s.,!?-]", " ", text)
    # Видалення зайвих пробілів
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text

def tokenize(text: str) -> list[str]:
    """
    Токенізація тексту на окремі слова та розділові знаки.
    """
    cleaned = clean_text_ua(text)
    # Токенізація з урахуванням українських апострофів та слів
    tokens = re.findall(r"\w+|[.,!?-]", cleaned)
    return tokens

def map_unlp_to_three_classes(label_value) -> int:
    val_str = str(label_value).strip().lower()
    
    if val_str in ["0", "white", "біла", "non-propaganda", "no_propaganda"]:
        return config.LABEL_TO_ID["white"]
    if val_str in ["1", "gray", "grey", "сіра"]:
        return config.LABEL_TO_ID["gray"]
    if val_str in ["2", "black", "чорна"]:
        return config.LABEL_TO_ID["black"]
    
    # Чорна пропаганда: прямі образи, наклеп, демонізація, залякування
    black_techniques = [
        "loaded_language", "name_calling", "labeling", "appeal_to_fear",
        "prejudice", "hate_speech", "smears", "black", "demonizing"
    ]
    
    # Сіра пропаганда: сумніви, викривлення, припущення, маніпуляції з контекстом
    gray_techniques = [
        "doubt", "exaggeration", "minimisation", "causal_oversimplification",
        "whataboutism", "straw_man", "red_herring", "gray", "grey",
        "flag_waving", "appeal_to_authority", "false_dilemma", "bandwagon",
        "thought-terminating_cliche", "repetition", "glittering_generalities"
    ]
    
    for tech in black_techniques:
        if tech in val_str:
            return config.LABEL_TO_ID["black"]
            
    for tech in gray_techniques:
        if tech in val_str:
            return config.LABEL_TO_ID["gray"]
            
    return config.LABEL_TO_ID["white"]

class Vocabulary:
    """
    Клас словника для взаємного перетворення слів та числових індексів.
    """
    def __init__(self, pad_token=config.PAD_TOKEN, unk_token=config.UNK_TOKEN):
        self.pad_token = pad_token
        self.unk_token = unk_token
        
        self.word2idx = {self.pad_token: 0, self.unk_token: 1}
        self.idx2word = {0: self.pad_token, 1: self.unk_token}
        self.freqs = Counter()

    def build_vocab(self, texts: list[str], max_size: int = config.MAX_VOCAB_SIZE):
        for text in texts:
            tokens = tokenize(text)
            self.freqs.update(tokens)
            
        most_common = self.freqs.most_common(max_size - 2)
        for idx, (word, _) in enumerate(most_common, start=2):
            self.word2idx[word] = idx
            self.idx2word[idx] = word

    def save(self, filepath: str):
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump({"word2idx": self.word2idx, "idx2word": self.idx2word}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, filepath: str):
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        vocab = cls()
        vocab.word2idx = data["word2idx"]
        vocab.idx2word = {int(k): v for k, v in data["idx2word"].items()}
        return vocab

    def __len__(self):
        return len(self.word2idx)

    def numericalize(self, text: str) -> list[int]:
        tokens = tokenize(text)
        return [self.word2idx.get(token, self.word2idx[self.unk_token]) for token in tokens]

class PropagandaDataset(Dataset):
    """
    Клас PyTorch Dataset для представлення навчальних даних.
    """
    def __init__(self, texts: list[str], labels: list[int], vocab: Vocabulary, max_len: int = config.MAX_SEQUENCE_LENGTH):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        indices = self.vocab.numericalize(text)
        
        # Обрізання або доповнення послідовності (padding)
        if len(indices) < self.max_len:
            indices = indices + [self.vocab.word2idx[config.PAD_TOKEN]] * (self.max_len - len(indices))
        else:
            indices = indices[:self.max_len]
            
        return {
            "input_ids": torch.tensor(indices, dtype=torch.long),
            "label": torch.tensor(label, dtype=torch.long),
            "original_text": text
        }

def load_data_from_file(filepath: str) -> tuple[list[str], list[int]]:
    """
    Завантажує файл датасету та автоматично визначає колонки з текстом і мітками.
    """
    if filepath.endswith(".csv"):
        df = pd.read_csv(filepath)
    elif filepath.endswith(".tsv"):
        df = pd.read_csv(filepath, sep="\t")
    elif filepath.endswith(".json") or filepath.endswith(".jsonl"):
        df = pd.read_json(filepath, lines=filepath.endswith(".jsonl"))
    else:
        raise ValueError(f"Непідтримуваний формат файлу: {filepath}")

    # Пошук колонок тексту
    text_col = None
    for candidate in ["text", "sentence", "content", "tweet", "message"]:
        if candidate in df.columns:
            text_col = candidate
            break
    if text_col is None:
        text_col = df.columns[0]

    # Пошук колонок міток
    label_col = None
    for candidate in ["label", "class", "propaganda_type", "technique", "category"]:
        if candidate in df.columns:
            label_col = candidate
            break
    if label_col is None:
        label_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]

    texts = df[text_col].astype(str).tolist()
    raw_labels = df[label_col].tolist()
    labels = [map_unlp_to_three_classes(lbl) for lbl in raw_labels]

    return texts, labels

def get_dataloader(filepath: str, vocab: Vocabulary, batch_size: int = config.BATCH_SIZE, shuffle: bool = True) -> DataLoader:
    texts, labels = load_data_from_file(filepath)
    dataset = PropagandaDataset(texts, labels, vocab)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)