"""
train.py
Скрипт обучения модели BiLSTM + Attention на реальных данных
unlp-2025-shared-task/data/techniques_classification/train.parquet
"""

import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score

import config
from data_preprocessing import (
    Vocabulary,
    PropagandaDataset,
    map_unlp_to_three_classes
)
from model import PropagandaBiLSTM

def load_techniques_dataset(parquet_path: str):
    """
    Загружает train.parquet из репозитория UNLP 2025,
    определяет колонки текста и техник, мапит их на 3 класса.
    """
    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"Файл не найден: {parquet_path}")

    print(f"[INFO] Чтение датасета: {parquet_path}")
    df = pd.read_parquet(parquet_path)
    print(f"[INFO] Доступные колонки: {list(df.columns)}")

    text_col = None
    for candidate in ["text", "sentence", "content", "span_text", "message"]:
        if candidate in df.columns:
            text_col = candidate
            break
    if text_col is None:
        text_col = df.columns[0]

    label_col = None
    for candidate in ["technique", "label", "techniques", "class", "category"]:
        if candidate in df.columns:
            label_col = candidate
            break
    if label_col is None:
        label_col = df.columns[1]

    print(f"[INFO] Выбраны колонки: текст -> '{text_col}', метка -> '{label_col}'")

    texts = []
    labels = []

    for _, row in df.iterrows():
        t = str(row[text_col]).strip()
        if not t:
            continue

        raw_label = row[label_col]
        if isinstance(raw_label, (list, np.ndarray)):
            mapped_lbl = config.LABEL_TO_ID["white"]
            for l in raw_label:
                m = map_unlp_to_three_classes(l)
                if m > mapped_lbl:
                    mapped_lbl = m
        else:
            mapped_lbl = map_unlp_to_three_classes(raw_label)

        texts.append(t)
        labels.append(mapped_lbl)

    return texts, labels

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        logits, _ = model(input_ids)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1).detach().cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.detach().cpu().numpy())

    return (
        total_loss / len(dataloader),
        accuracy_score(all_labels, all_preds),
        f1_score(all_labels, all_preds, average="macro", zero_division=0)
    )

def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["label"].to(device)

            logits, _ = model(input_ids)
            loss = criterion(logits, labels)

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    return (
        total_loss / len(dataloader),
        accuracy_score(all_labels, all_preds),
        f1_score(all_labels, all_preds, average="macro", zero_division=0),
        all_labels,
        all_preds
    )

def main():
    print("=" * 60)
    print(" Обучение модели на UNLP 2025: techniques_classification")
    print("=" * 60)
    print(f"Используемое устройство: {config.DEVICE}")
    if config.DEVICE.type == "cuda":
        print(f"Видеокарта: {torch.cuda.get_device_name(0)}")

    texts, labels = load_techniques_dataset(config.TRAIN_PARQUET_PATH)
    print(f"Всего загружено записей: {len(texts)}")

    counts = pd.Series(labels).value_counts().to_dict()
    for class_id, count in counts.items():
        print(f"  - {config.ID_TO_LABEL[class_id]}: {count} примеров")

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.15, random_state=42, stratify=labels
    )

    vocab = Vocabulary()
    vocab.build_vocab(train_texts, max_size=config.MAX_VOCAB_SIZE)
    vocab.save(config.VOCAB_SAVE_PATH)
    print(f"Словарь сохранен: {config.VOCAB_SAVE_PATH} (размер: {len(vocab)})")

    train_ds = PropagandaDataset(train_texts, train_labels, vocab, max_len=config.MAX_SEQUENCE_LENGTH)
    val_ds = PropagandaDataset(val_texts, val_labels, vocab, max_len=config.MAX_SEQUENCE_LENGTH)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False)

    model = PropagandaBiLSTM(
        vocab_size=len(vocab),
        embedding_dim=config.EMBEDDING_DIM,
        hidden_dim=config.HIDDEN_DIM,
        num_classes=config.NUM_CLASSES,
        num_layers=config.NUM_LAYERS,
        bidirectional=config.BIDIRECTIONAL,
        dropout=config.DROPOUT
    ).to(config.DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=config.LEARNING_RATE)

    best_f1 = -1.0
    for epoch in range(1, config.EPOCHS + 1):
        tr_loss, tr_acc, tr_f1 = train_epoch(model, train_loader, criterion, optimizer, config.DEVICE)
        vl_loss, vl_acc, vl_f1, _, _ = evaluate(model, val_loader, criterion, config.DEVICE)

        print(
            f"Эпоха [{epoch:02d}/{config.EPOCHS:02d}] "
            f"| Train Loss: {tr_loss:.4f} Acc: {tr_acc:.3f} F1: {tr_f1:.3f} "
            f"| Val Loss: {vl_loss:.4f} Acc: {vl_acc:.3f} F1: {vl_f1:.3f}"
        )

        if vl_f1 > best_f1:
            best_f1 = vl_f1
            torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
            print(f"  --> Сохранены веса лучшей модели (Macro-F1 = {best_f1:.4f})")

    print("\n" + "=" * 60)
    print(" Результаты на валидационной выборке")
    print("=" * 60)
    model.load_state_dict(torch.load(config.MODEL_SAVE_PATH, map_location=config.DEVICE, weights_only=True))
    _, _, _, y_true, y_pred = evaluate(model, val_loader, criterion, config.DEVICE)

    target_names = [config.ID_TO_LABEL[i] for i in range(config.NUM_CLASSES)]
    print(classification_report(y_true, y_pred, target_names=target_names, zero_division=0))
    print(f"Веса сохранены в: {config.MODEL_SAVE_PATH}")

if __name__ == "__main__":
    main()