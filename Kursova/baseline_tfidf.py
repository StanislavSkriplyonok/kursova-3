"""
baseline_tfidf.py
Baseline model: TF-IDF features + Logistic Regression (4 classes).

The baseline is trained on exactly the same training split as the neural
networks and evaluated on the same validation and test data, so the
comparison in evaluate.py is fair. The fitted pipeline is saved with joblib.
"""

import time

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline

import config
from data_preprocessing import (
    load_hate_lexicon,
    load_test_data,
    load_train_data,
    preprocess_for_tfidf,
    split_train_val,
)


def build_pipeline() -> Pipeline:
    """TF-IDF (word 1-2 grams) + multinomial Logistic Regression."""
    vectorizer = TfidfVectorizer(
        preprocessor=preprocess_for_tfidf,  # cleaning + tokenization from data_preprocessing
        tokenizer=str.split,                # the preprocessor already joined tokens with spaces
        token_pattern=None,
        lowercase=False,
        ngram_range=config.TFIDF_NGRAM_RANGE,
        max_features=config.TFIDF_MAX_FEATURES,
        min_df=2,
        sublinear_tf=True,
    )
    classifier = LogisticRegression(
        C=config.LOGREG_C,
        max_iter=config.LOGREG_MAX_ITER,
        class_weight="balanced",
        random_state=config.SEED,
    )
    return Pipeline([("tfidf", vectorizer), ("logreg", classifier)])


def train_baseline(texts: list, labels: list) -> Pipeline:
    pipeline = build_pipeline()
    pipeline.fit(texts, labels)
    return pipeline


def load_baseline(path: str = config.TFIDF_MODEL_PATH) -> Pipeline:
    return joblib.load(path)


def print_top_features(pipeline: Pipeline, top_n: int = 10):
    """Words and n-grams with the largest positive weight for each class."""
    features = np.array(pipeline.named_steps["tfidf"].get_feature_names_out())
    coefficients = pipeline.named_steps["logreg"].coef_

    print("\nНайважливіші ознаки для кожного класу:")
    for class_id in range(config.NUM_CLASSES):
        top_idx = np.argsort(coefficients[class_id])[::-1][:top_n]
        print(f"  {config.ID_TO_SHORT_LABEL[class_id]:<9} {', '.join(features[top_idx])}")


def report(title: str, y_true: list, y_pred: list):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(f"Macro-F1: {f1_score(y_true, y_pred, average='macro'):.4f}")
    target_names = [config.ID_TO_SHORT_LABEL[i] for i in range(config.NUM_CLASSES)]
    print(classification_report(y_true, y_pred, target_names=target_names,
                                digits=3, zero_division=0))


def main():
    lexicon = load_hate_lexicon()
    train_full = load_train_data(lexicon)
    test_df = load_test_data(lexicon)
    train_df, val_df = split_train_val(train_full)
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    start = time.time()
    pipeline = train_baseline(train_df["content"].tolist(), train_df["label"].tolist())
    print(f"Навчання завершено за {time.time() - start:.1f} с")
    print("Ознак TF-IDF:", len(pipeline.named_steps["tfidf"].vocabulary_))

    val_pred = pipeline.predict(val_df["content"].tolist())
    report("Валідаційна вибірка", val_df["label"].tolist(), val_pred)

    test_pred = pipeline.predict(test_df["content"].tolist())
    report("Тестова вибірка (solution.csv)", test_df["label"].tolist(), test_pred)

    print_top_features(pipeline)

    joblib.dump(pipeline, config.TFIDF_MODEL_PATH)
    print(f"\nМодель збережено: {config.TFIDF_MODEL_PATH}")


if __name__ == "__main__":
    main()
