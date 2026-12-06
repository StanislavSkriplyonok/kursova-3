"""
evaluate.py
Evaluation of all four models on the test set (solution.csv, 5735 posts):
  - TF-IDF + Logistic Regression
  - LSTM (unidirectional)
  - BiLSTM
  - BiLSTM + Attention

Outputs (in the results folder):
  - model_comparison.csv / model_comparison.png: main metrics table
  - model_comparison_per_class.csv: F1 for each class
  - model_comparison_by_language.csv: accuracy and macro-F1 for uk / ru
  - confusion_matrix.png: confusion matrix of the main model (BiLSTM + Attention)
  - roc_curves.png: ROC curves of the main model (one-vs-rest + macro-average)
  - predictions_test.csv: predictions of every model for error analysis
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

import config
from baseline_tfidf import load_baseline
from data_preprocessing import (
    Vocabulary,
    load_hate_lexicon,
    load_test_data,
    make_dataloader,
)
from model import build_model, count_parameters

PER_CLASS_CSV_PATH = os.path.join(config.RESULTS_DIR, "model_comparison_per_class.csv")
BY_LANGUAGE_CSV_PATH = os.path.join(config.RESULTS_DIR, "model_comparison_by_language.csv")
PREDICTIONS_CSV_PATH = os.path.join(config.RESULTS_DIR, "predictions_test.csv")
ROC_CURVES_PNG_PATH = os.path.join(config.RESULTS_DIR, "roc_curves.png")

N_BOOTSTRAP = 500  # resamples for the confidence interval of macro-F1


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------
def predict_tfidf(texts: list):
    """Returns class probabilities [n, 4] and the number of parameters."""
    pipeline = load_baseline()
    classifier = pipeline.named_steps["logreg"]
    assert list(classifier.classes_) == list(range(config.NUM_CLASSES))
    probs = pipeline.predict_proba(texts)
    n_params = classifier.coef_.size + classifier.intercept_.size
    return probs, n_params


def predict_neural(model_name: str, vocab: Vocabulary, texts: list, labels: list):
    """Returns class probabilities [n, 4] and the number of parameters."""
    device = config.DEVICE
    model = build_model(model_name, vocab_size=len(vocab))
    state_dict = torch.load(config.MODEL_SAVE_PATHS[model_name],
                            map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    loader = make_dataloader(texts, labels, vocab, batch_size=64, shuffle=False)
    all_probs = []
    with torch.no_grad():
        for batch in loader:
            logits, _ = model(batch["input_ids"].to(device))
            all_probs.extend(torch.softmax(logits, dim=1).cpu().tolist())

    return np.array(all_probs), count_parameters(model)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def bootstrap_f1_interval(y_true: np.ndarray, y_pred: np.ndarray, seed: int = config.SEED):
    """95% confidence interval of macro-F1 (bootstrap over test posts)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, size=n)
        scores.append(f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0))
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    y_pred = probs.argmax(axis=1)
    low, high = bootstrap_f1_interval(y_true, y_pred)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "roc_auc_macro": roc_auc_score(y_true, probs, multi_class="ovr", average="macro"),
        "f1_ci_low": low,
        "f1_ci_high": high,
    }


# ---------------------------------------------------------------------------
# Tables and plots
# ---------------------------------------------------------------------------
def build_main_table(results: dict) -> pd.DataFrame:
    rows = []
    for name, res in results.items():
        m = res["metrics"]
        rows.append({
            "Модель": config.MODEL_DISPLAY_NAMES[name],
            "Accuracy": m["accuracy"],
            "Precision (macro)": m["precision_macro"],
            "Recall (macro)": m["recall_macro"],
            "F1 (macro)": m["f1_macro"],
            "F1 (weighted)": m["f1_weighted"],
            "ROC-AUC (macro)": m["roc_auc_macro"],
            "F1 (macro), 95% ДІ": f"{m['f1_ci_low']:.3f}-{m['f1_ci_high']:.3f}",
            "Параметрів": res["params"],
        })
    return pd.DataFrame(rows)


def save_table_image(table: pd.DataFrame, save_path: str):
    """Render the table; the best value of every metric column is bold and green."""
    metric_cols = ["Accuracy", "Precision (macro)", "Recall (macro)",
                   "F1 (macro)", "F1 (weighted)", "ROC-AUC (macro)"]

    cell_text = []
    for _, row in table.iterrows():
        cell_text.append([
            row["Модель"],
            *[f"{row[c]:.4f}" for c in metric_cols],
            row["F1 (macro), 95% ДІ"],
            f"{int(row['Параметрів']):,}",
        ])

    fig, ax = plt.subplots(figsize=(15, 1.2 + 0.6 * len(table)))
    ax.axis("off")
    mpl_table = ax.table(cellText=cell_text, colLabels=list(table.columns),
                         loc="center", cellLoc="center")
    mpl_table.auto_set_font_size(False)
    mpl_table.set_fontsize(10)
    mpl_table.scale(1, 1.8)
    mpl_table.auto_set_column_width(list(range(len(table.columns))))

    for col_idx, col_name in enumerate(table.columns):
        cell = mpl_table[0, col_idx]
        cell.set_facecolor("#dbe5f1")
        cell.set_text_props(fontweight="bold")
        if col_name in metric_cols:
            best_row = int(table[col_name].values.argmax())
            best_cell = mpl_table[best_row + 1, col_idx]
            best_cell.set_facecolor("#d9f2d9")
            best_cell.set_text_props(fontweight="bold")

    ax.set_title("Порівняння моделей на тестовій вибірці (4 класи)", fontsize=13, pad=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, title: str, save_path: str):
    labels = list(range(config.NUM_CLASSES))
    names = [config.ID_TO_SHORT_LABEL[i] for i in labels]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ConfusionMatrixDisplay(cm, display_labels=names).plot(
        ax=axes[0], cmap="Blues", colorbar=False, values_format="d")
    axes[0].set_title("Кількість постів")

    ConfusionMatrixDisplay(cm_norm, display_labels=names).plot(
        ax=axes[1], cmap="Blues", colorbar=False, values_format=".2f")
    axes[1].set_title("Частка від справжнього класу (recall)")

    for ax in axes:
        ax.set_xlabel("Передбачений клас")
        ax.set_ylabel("Справжній клас")

    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    return cm


def save_roc_curves(y_true: np.ndarray, probs: np.ndarray, title: str, save_path: str) -> dict:
    """One-vs-rest ROC curve for every class plus the macro-average curve."""
    classes = list(range(config.NUM_CLASSES))
    y_bin = label_binarize(y_true, classes=classes)
    fpr_grid = np.linspace(0, 1, 200)

    fig, ax = plt.subplots(figsize=(7, 6))
    class_aucs, tprs = {}, []
    for i in classes:
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        class_aucs[i] = auc(fpr, tpr)
        tprs.append(np.interp(fpr_grid, fpr, tpr))
        ax.plot(fpr, tpr, lw=2,
                label=f"{config.ID_TO_SHORT_LABEL[i]} (AUC = {class_aucs[i]:.3f})")

    # The macro AUC is the mean of the class AUCs (same as in the main table)
    macro_auc = float(np.mean(list(class_aucs.values())))
    ax.plot(fpr_grid, np.mean(tprs, axis=0), color="black", lw=2.5, linestyle="-.",
            label=f"Macro-average (AUC = {macro_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    return class_aucs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    lexicon = load_hate_lexicon()
    test_df = load_test_data(lexicon)
    texts = test_df["content"].tolist()
    y_true = test_df["label"].to_numpy()
    print(f"Тестова вибірка: {len(test_df)} постів")

    vocab = Vocabulary.load(config.VOCAB_SAVE_PATH)

    # 1. Predictions of every available model
    results = {}
    for name in config.MODEL_NAMES:
        try:
            if name == "tfidf_logreg":
                probs, n_params = predict_tfidf(texts)
            else:
                probs, n_params = predict_neural(name, vocab, texts, y_true.tolist())
        except FileNotFoundError:
            print(f"[!] Пропущено {name}: файл моделі не знайдено (спершу навчіть її).")
            continue

        results[name] = {
            "probs": probs,
            "y_pred": probs.argmax(axis=1),
            "params": n_params,
            "metrics": compute_metrics(y_true, probs),
        }
        print(f"Готово: {config.MODEL_DISPLAY_NAMES[name]}")

    if not results:
        raise SystemExit("Жодної моделі не знайдено.")

    # 2. Main table
    print("\n" + "=" * 70)
    print(" Основна таблиця метрик (тестова вибірка)")
    print("=" * 70)
    table = build_main_table(results)
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(table.round(4).to_string(index=False))
    table.round(4).to_csv(config.RESULTS_TABLE_CSV_PATH, index=False, encoding="utf-8-sig")
    save_table_image(table, config.RESULTS_TABLE_PNG_PATH)

    # 3. F1 for every class
    per_class_rows = []
    for name, res in results.items():
        f1s = f1_score(y_true, res["y_pred"], average=None,
                       labels=list(range(config.NUM_CLASSES)), zero_division=0)
        row = {"Модель": config.MODEL_DISPLAY_NAMES[name]}
        row.update({f"F1: {config.ID_TO_SHORT_LABEL[i]}": f1s[i] for i in range(config.NUM_CLASSES)})
        per_class_rows.append(row)
    per_class = pd.DataFrame(per_class_rows)
    print("\n" + "=" * 70)
    print(" F1 за класами")
    print("=" * 70)
    print(per_class.round(4).to_string(index=False))
    per_class.round(4).to_csv(PER_CLASS_CSV_PATH, index=False, encoding="utf-8-sig")

    # 4. Metrics by language
    lang_rows = []
    for name, res in results.items():
        row = {"Модель": config.MODEL_DISPLAY_NAMES[name]}
        for lang in ["uk", "ru"]:
            mask = (test_df["lang"] == lang).to_numpy()
            row[f"Accuracy ({lang})"] = accuracy_score(y_true[mask], res["y_pred"][mask])
            row[f"F1 macro ({lang})"] = f1_score(y_true[mask], res["y_pred"][mask],
                                                 average="macro", zero_division=0)
        lang_rows.append(row)
    by_language = pd.DataFrame(lang_rows)
    print("\n" + "=" * 70)
    print(" Метрики за мовою (за евристикою; uk / ru)")
    print("=" * 70)
    print(by_language.round(4).to_string(index=False))
    by_language.round(4).to_csv(BY_LANGUAGE_CSV_PATH, index=False, encoding="utf-8-sig")

    # 5. Confusion matrix and report of the main model
    if config.MAIN_MODEL_NAME in results:
        main_res = results[config.MAIN_MODEL_NAME]
        title = f"Матриця невідповідностей: {config.MODEL_DISPLAY_NAMES[config.MAIN_MODEL_NAME]}"
        cm = save_confusion_matrix(y_true, main_res["y_pred"], title, config.CONFUSION_MATRIX_PNG_PATH)

        print("\n" + "=" * 70)
        print(f" {title}")
        print("=" * 70)
        print(cm)
        target_names = [config.ID_TO_SHORT_LABEL[i] for i in range(config.NUM_CLASSES)]
        print(classification_report(y_true, main_res["y_pred"],
                                    target_names=target_names, digits=3, zero_division=0))

        roc_title = f"ROC-криві: {config.MODEL_DISPLAY_NAMES[config.MAIN_MODEL_NAME]}"
        class_aucs = save_roc_curves(y_true, main_res["probs"], roc_title, ROC_CURVES_PNG_PATH)
        print("ROC-AUC за класами:",
              {config.ID_TO_SHORT_LABEL[i]: round(a, 3) for i, a in class_aucs.items()})
    else:
        print(f"\n[!] Основну модель {config.MAIN_MODEL_NAME} не знайдено, матрицю не побудовано.")

    # 6. Predictions for error analysis
    predictions = pd.DataFrame({
        "id": test_df["id"],
        "lang": test_df["lang"],
        "Usage": test_df["Usage"],
        "true": y_true,
    })
    for name, res in results.items():
        predictions[name] = res["y_pred"]
    predictions.to_csv(PREDICTIONS_CSV_PATH, index=False, encoding="utf-8-sig")

    print("\nЗбережено в папку results:")
    for path in [config.RESULTS_TABLE_CSV_PATH, config.RESULTS_TABLE_PNG_PATH,
                 PER_CLASS_CSV_PATH, BY_LANGUAGE_CSV_PATH,
                 config.CONFUSION_MATRIX_PNG_PATH, ROC_CURVES_PNG_PATH, PREDICTIONS_CSV_PATH]:
        print("  -", os.path.basename(path))


if __name__ == "__main__":
    main()
