"""
train.py
Training of the neural models: lstm, bilstm, bilstm_attention.

For each model:
  - CrossEntropyLoss with class weights, Adam, gradient clipping;
  - the best epoch is chosen by validation macro-F1 (early stopping);
  - the best weights are saved to saved_models/<model>.pt;
  - the training history is saved to results/training_history.json.

Usage:
    python train.py                       # train all three models
    python train.py --models bilstm       # train only the selected models
"""

import argparse
import json
import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import Adam

import config
from data_preprocessing import (
    Vocabulary,
    compute_class_weights,
    load_hate_lexicon,
    load_train_data,
    make_dataloader,
    split_train_val,
)
from model import build_model, count_parameters

TRAINING_CURVES_PNG_PATH = os.path.join(config.RESULTS_DIR, "training_curves.png")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss, n_samples = 0.0, 0
    all_preds, all_labels = [], []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        logits, _ = model(input_ids)
        loss = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        n_samples += labels.size(0)
        all_preds.extend(logits.argmax(dim=1).detach().cpu().tolist())
        all_labels.extend(labels.detach().cpu().tolist())

    return (
        total_loss / n_samples,
        accuracy_score(all_labels, all_preds),
        f1_score(all_labels, all_preds, average="macro", zero_division=0),
    )


def evaluate_epoch(model, dataloader, criterion, device):
    """Returns loss, accuracy, macro-F1, true labels, predictions, probabilities."""
    model.eval()
    total_loss, n_samples = 0.0, 0
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["label"].to(device)

            logits, _ = model(input_ids)
            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            n_samples += labels.size(0)
            all_preds.extend(logits.argmax(dim=1).cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            all_probs.extend(torch.softmax(logits, dim=1).cpu().tolist())

    return (
        total_loss / n_samples,
        accuracy_score(all_labels, all_preds),
        f1_score(all_labels, all_preds, average="macro", zero_division=0),
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs),
    )


def train_model(model_name, vocab, train_df, val_df, class_weights, device):
    """Train one model and return its history and summary."""
    # The same seed for every model makes the comparison fair
    set_seed(config.SEED)

    train_loader = make_dataloader(
        train_df["content"].tolist(), train_df["label"].tolist(),
        vocab, shuffle=True,
    )
    val_loader = make_dataloader(
        val_df["content"].tolist(), val_df["label"].tolist(),
        vocab, shuffle=False,
    )

    model = build_model(model_name, vocab_size=len(vocab)).to(device)
    n_params = count_parameters(model)

    weight = class_weights.to(device) if config.USE_CLASS_WEIGHTS else None
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = Adam(model.parameters(), lr=config.LEARNING_RATE,
                     weight_decay=config.WEIGHT_DECAY)

    print("\n" + "=" * 70)
    print(f" {config.MODEL_DISPLAY_NAMES[model_name]} ({model_name}), параметрів: {n_params:,}")
    print("=" * 70)

    epochs_log = []
    best_f1, best_epoch, epochs_without_improvement = -1.0, 0, 0
    start = time.time()

    for epoch in range(1, config.EPOCHS + 1):
        tr_loss, tr_acc, tr_f1 = train_epoch(model, train_loader, criterion, optimizer, device)
        vl_loss, vl_acc, vl_f1, _, _, _ = evaluate_epoch(model, val_loader, criterion, device)

        epochs_log.append({
            "epoch": epoch,
            "train_loss": tr_loss, "train_acc": tr_acc, "train_f1": tr_f1,
            "val_loss": vl_loss, "val_acc": vl_acc, "val_f1": vl_f1,
        })
        print(
            f"Епоха [{epoch:02d}/{config.EPOCHS:02d}] "
            f"| Train Loss: {tr_loss:.4f} Acc: {tr_acc:.3f} F1: {tr_f1:.3f} "
            f"| Val Loss: {vl_loss:.4f} Acc: {vl_acc:.3f} F1: {vl_f1:.3f}"
        )

        if vl_f1 > best_f1:
            best_f1, best_epoch, epochs_without_improvement = vl_f1, epoch, 0
            torch.save(model.state_dict(), config.MODEL_SAVE_PATHS[model_name])
            print(f"  --> Збережено найкращі ваги (Val Macro-F1 = {best_f1:.4f})")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.EARLY_STOPPING_PATIENCE:
                print(f"  Рання зупинка: {config.EARLY_STOPPING_PATIENCE} епох без покращення.")
                break

    seconds = time.time() - start
    print(f"Найкраща епоха: {best_epoch}, Val Macro-F1: {best_f1:.4f}, час: {seconds:.0f} с")

    return {
        "epochs": epochs_log,
        "best_epoch": best_epoch,
        "best_val_f1": best_f1,
        "params": n_params,
        "train_seconds": seconds,
    }


def load_history() -> dict:
    if os.path.exists(config.TRAINING_HISTORY_PATH):
        with open(config.TRAINING_HISTORY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_history(history: dict):
    with open(config.TRAINING_HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def plot_training_curves(history: dict, save_path: str):
    """Validation loss and macro-F1 per epoch for every trained model."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for name in config.NEURAL_MODEL_NAMES:
        if name not in history:
            continue
        epochs = [e["epoch"] for e in history[name]["epochs"]]
        label = config.MODEL_DISPLAY_NAMES[name]
        axes[0].plot(epochs, [e["val_loss"] for e in history[name]["epochs"]], marker="o", label=label)
        axes[1].plot(epochs, [e["val_f1"] for e in history[name]["epochs"]], marker="o", label=label)

    axes[0].set_title("Val Loss за епохами")
    axes[1].set_title("Val Macro-F1 за епохами")
    for ax in axes:
        ax.set_xlabel("Епоха")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("Loss")
    axes[1].set_ylabel("Macro-F1")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=config.NEURAL_MODEL_NAMES,
                        choices=config.NEURAL_MODEL_NAMES,
                        help="які моделі навчати (за замовчуванням усі три)")
    args = parser.parse_args()

    set_seed(config.SEED)
    device = config.DEVICE
    print(f"Пристрій: {device}")
    if device.type == "cuda":
        print(f"Відеокарта: {torch.cuda.get_device_name(0)}")

    lexicon = load_hate_lexicon()
    train_full = load_train_data(lexicon)
    train_df, val_df = split_train_val(train_full)
    print(f"Train: {len(train_df)}, Val: {len(val_df)}")

    # The vocabulary is built on the training split only
    vocab = Vocabulary()
    vocab.build_vocab(train_df["content"].tolist())
    vocab.save(config.VOCAB_SAVE_PATH)
    print(f"Словник: {len(vocab)} слів")

    class_weights = compute_class_weights(train_df["label"].tolist())
    print("Ваги класів:",
          {config.ID_TO_SHORT_LABEL[i]: round(float(w), 3) for i, w in enumerate(class_weights)})

    history = load_history()
    for model_name in args.models:
        history[model_name] = train_model(
            model_name, vocab, train_df, val_df, class_weights, device
        )
        save_history(history)  # saved after every model in case of interruption

    plot_training_curves(history, TRAINING_CURVES_PNG_PATH)

    print("\n" + "=" * 70)
    print(" Підсумок навчання")
    print("=" * 70)
    print(f"{'Модель':<30} {'Параметрів':>12} {'Епоха':>6} {'Val F1':>8} {'Час, с':>8}")
    for name in config.NEURAL_MODEL_NAMES:
        if name in history:
            h = history[name]
            print(f"{config.MODEL_DISPLAY_NAMES[name]:<30} {h['params']:>12,} "
                  f"{h['best_epoch']:>6} {h['best_val_f1']:>8.4f} {h['train_seconds']:>8.0f}")
    print(f"\nГрафік збережено: {TRAINING_CURVES_PNG_PATH}")


if __name__ == "__main__":
    main()
