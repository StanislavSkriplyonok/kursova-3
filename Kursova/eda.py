"""
eda.py
Exploratory data analysis for the UNLP 2025 dataset and preparation of the
hate / abuse lexicon used by the class mapping rule (variant B).

What this script does:
  1. Loads train.parquet and the test set (test.csv + both solution.csv files).
  2. Prints basic statistics (languages, techniques, text lengths).
  3. Checks the language heuristic that is used for test posts.
  4. Generates hate_lexicon_candidates.txt from spans of loaded_language
     posts (to be reviewed by hand and saved as hate_lexicon.txt).
  5. Prints the 4-class distribution (without and with the lexicon)
     and saves a chart.

The mapping function here is only a preview. The final version lives in
data_preprocessing.py and follows the same rules.
"""

import ast
import math
import os
import re
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

# A word is a sequence of letters, optionally joined by apostrophes
WORD_RE = re.compile(r"[^\W\d_]+(?:['’ʼ`][^\W\d_]+)*")

# Lexicon candidate generation settings
STEM_LEN = 5            # words are grouped by their first letters (inflections)
MIN_SPAN_COUNT = 2      # minimum occurrences inside loaded_language spans
MIN_STEM_LENGTH = 4     # ignore very short stems
MIN_SCORE_RATIO = 3.0   # stem must be at least 3x more frequent inside spans
MAX_CANDIDATES = 400


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def section(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def words(text: str) -> list:
    return WORD_RE.findall(text.lower())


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


def span_texts(content: str, spans: list) -> list:
    return [content[s:e].lower() for s, e in spans]


def text_outside_spans(content: str, spans: list) -> str:
    """Return the text with all span fragments removed."""
    keep = np.ones(len(content), dtype=bool)
    for s, e in spans:
        keep[s:e] = False
    return "".join(ch for ch, k in zip(content, keep) if k)


def detect_language(text: str) -> str:
    """Heuristic language detection based on letters unique to ru / uk."""
    low = text.lower()
    ru = sum(low.count(ch) for ch in config.RU_ONLY_CHARS)
    uk = sum(low.count(ch) for ch in config.UK_ONLY_CHARS)
    if ru > uk:
        return "ru"
    if uk > ru:
        return "uk"
    return "unknown"


def stem_of(word: str) -> str:
    return word[:STEM_LEN]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_train() -> pd.DataFrame:
    df = pd.read_parquet(config.TRAIN_PARQUET_PATH)
    df["techs"] = df["techniques"].apply(parse_techniques)
    df["spans"] = df["trigger_words"].apply(parse_spans)
    return df


def load_test() -> pd.DataFrame:
    """Join test.csv (texts) with both solution.csv files (labels, spans)."""
    test = pd.read_csv(config.TECH_TEST_CSV_PATH)
    tech = pd.read_csv(config.TECH_SOLUTION_CSV_PATH)
    span = pd.read_csv(config.SPAN_SOLUTION_CSV_PATH)

    df = test.merge(tech, on="id", how="inner")
    df = df.merge(span[["id", "trigger_words"]], on="id", how="left")

    df["techs"] = df[config.TECHNIQUES].apply(
        lambda row: [t for t in config.TECHNIQUES if row[t] == 1], axis=1
    )
    df["spans"] = df["trigger_words"].apply(parse_spans)
    return df


# ---------------------------------------------------------------------------
# Hate lexicon
# ---------------------------------------------------------------------------
def load_lexicon(path: str) -> list:
    """Read a lexicon file: one stem per line, '#' starts a comment."""
    if not os.path.exists(path):
        return []
    stems = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stem = line.split("#")[0].strip().lower()
            if stem:
                stems.append(stem)
    return stems


def build_hate_candidates(df: pd.DataFrame) -> list:
    """
    Find stems that are frequent inside loaded_language spans and rare in the
    rest of the text. Only posts whose ONLY technique is loaded_language are
    used for spans, so every span there is surely a loaded_language span.
    """
    span_counter = Counter()
    other_counter = Counter()
    forms = defaultdict(Counter)

    for content, techs, spans in zip(df["content"], df["techs"], df["spans"]):
        if techs == [config.NEUTRAL_TECHNIQUE]:
            for s, e in spans:
                for w in words(content[s:e]):
                    span_counter[stem_of(w)] += 1
                    forms[stem_of(w)][w] += 1
        for w in words(text_outside_spans(content, spans)):
            other_counter[stem_of(w)] += 1

    total_span = sum(span_counter.values())
    total_other = sum(other_counter.values())

    candidates = []
    for stem, a in span_counter.items():
        if a < MIN_SPAN_COUNT or len(stem) < MIN_STEM_LENGTH:
            continue
        b = other_counter.get(stem, 0)
        # Smoothed ratio of relative frequencies (inside spans / outside spans)
        ratio = ((a + 0.5) / total_span) / ((b + 0.5) / total_other)
        if ratio < MIN_SCORE_RATIO:
            continue
        top_forms = [w for w, _ in forms[stem].most_common(3)]
        candidates.append((stem, a, b, ratio, top_forms))

    candidates.sort(key=lambda x: (-x[3], -x[1]))
    return candidates[:MAX_CANDIDATES]


def save_candidates(candidates: list, path: str):
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Candidates for the hate / abuse lexicon (auto-generated).\n")
        f.write("# Review: delete every line that is NOT an insult, hate speech\n")
        f.write("# or dehumanization. Words are matched as prefixes (stems).\n")
        f.write("# Save the cleaned file as hate_lexicon.txt (same format).\n")
        f.write("# Text after '#' on a line is ignored.\n\n")
        for stem, a, b, ratio, top_forms in candidates:
            f.write(f"{stem}   # in_spans={a} outside={b} forms: {', '.join(top_forms)}\n")


# ---------------------------------------------------------------------------
# Class mapping preview (variant B)
# ---------------------------------------------------------------------------
def has_hate_match(texts: list, lexicon: list) -> bool:
    if not lexicon:
        return False
    for text in texts:
        for w in words(text):
            if any(w.startswith(stem) for stem in lexicon):
                return True
    return False


def map_to_class(techs: list, texts_of_spans: list, lexicon: list) -> int:
    """The most severe level wins (none=0, white=1, gray=2, black=3)."""
    techs_set = set(techs)

    if techs_set & config.BLACK_TECHNIQUES:
        return config.LABEL_TO_ID["black"]
    if config.NEUTRAL_TECHNIQUE in techs_set and has_hate_match(texts_of_spans, lexicon):
        return config.LABEL_TO_ID["black"]
    if techs_set & config.GRAY_TECHNIQUES:
        return config.LABEL_TO_ID["gray"]
    if techs_set & config.WHITE_TECHNIQUES:
        return config.LABEL_TO_ID["white"]
    if config.NEUTRAL_TECHNIQUE in techs_set:
        return config.LABEL_TO_ID["gray"]
    return config.LABEL_TO_ID["none"]


def class_series(df: pd.DataFrame, lexicon: list) -> pd.Series:
    return pd.Series(
        [
            map_to_class(techs, span_texts(content, spans), lexicon)
            for content, techs, spans in zip(df["content"], df["techs"], df["spans"])
        ],
        index=df.index,
    )


def distribution(series: pd.Series) -> pd.Series:
    counts = series.value_counts().reindex(range(config.NUM_CLASSES), fill_value=0)
    counts.index = [config.ID_TO_SHORT_LABEL[i] for i in counts.index]
    return counts


def print_distribution(title: str, series: pd.Series):
    counts = distribution(series)
    shares = (counts / counts.sum() * 100).round(1)
    print(f"\n{title}")
    print(pd.DataFrame({"постів": counts, "частка, %": shares}))


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def plot_distributions(named_series: dict, save_path: str):
    labels = [config.ID_TO_SHORT_LABEL[i] for i in range(config.NUM_CLASSES)]
    x = np.arange(len(labels))
    width = 0.8 / len(named_series)

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (name, series) in enumerate(named_series.items()):
        counts = distribution(series)
        shares = counts / counts.sum() * 100
        bars = ax.bar(x + i * width, shares.values, width, label=name)
        for bar, value in zip(bars, shares.values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f"{value:.1f}", ha="center", fontsize=8)

    ax.set_xticks(x + width * (len(named_series) - 1) / 2)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Частка постів, %")
    ax.set_title("Розподіл за 4 класами")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    train = load_train()
    test = load_test()

    # 1. Train overview
    section("1. Навчальна вибірка (train.parquet)")
    print("Розмір:", train.shape)
    print("\nМова:")
    print(train["lang"].value_counts().to_string())
    print("\nКількість технік у пості:")
    print(train["techs"].str.len().value_counts().sort_index().to_string())
    print("\nТехніки:")
    tech_counter = Counter(t for lst in train["techs"] for t in lst)
    print(pd.Series(tech_counter).sort_values(ascending=False).to_string())

    # 2. Test overview
    section("2. Тестова вибірка (solution.csv + test.csv)")
    print("Розмір:", test.shape)
    print("Usage:", test["Usage"].value_counts().to_dict())
    print("Постів без технік:", int((test["techs"].str.len() == 0).sum()))

    # 3. Language heuristic
    section("3. Перевірка визначення мови за літерами")
    train["lang_detected"] = train["content"].apply(detect_language)
    print(pd.crosstab(train["lang"], train["lang_detected"]))
    test["lang_detected"] = test["content"].apply(detect_language)
    print("\nТестова вибірка (за евристикою):")
    print(test["lang_detected"].value_counts().to_string())

    # 4. Text lengths in tokens
    section("4. Довжина текстів у словах")
    n_tokens = train["content"].apply(lambda t: len(words(t)))
    print(n_tokens.describe().round(1).to_string())
    share_long = (n_tokens > config.MAX_SEQUENCE_LENGTH).mean() * 100
    print(f"\nПостів довших за {config.MAX_SEQUENCE_LENGTH} слів: {share_long:.1f}%")

    # 5. Hate lexicon
    section("5. Лексикон ворожої мови та образ")
    candidates = build_hate_candidates(train)
    save_candidates(candidates, config.HATE_LEXICON_CANDIDATES_PATH)
    print(f"Кандидатів знайдено: {len(candidates)}")
    print(f"Збережено в: {config.HATE_LEXICON_CANDIDATES_PATH}")
    print("\nТоп-40 кандидатів (основа / у спанах / поза спанами / форми):")
    for stem, a, b, ratio, top_forms in candidates[:40]:
        print(f"  {stem:<8} {a:>4} {b:>5}   {', '.join(top_forms)}")

    lexicon = load_lexicon(config.HATE_LEXICON_PATH)
    if lexicon:
        print(f"\nЗавантажено hate_lexicon.txt: {len(lexicon)} основ.")
    else:
        print("\nФайл hate_lexicon.txt ще не створено.")
        print("Перегляньте кандидатів, видаліть зайві рядки й збережіть як hate_lexicon.txt.")

    # 6. Class distribution
    section("6. Розподіл за 4 класами")
    train_a = class_series(train, [])
    test_a = class_series(test, [])
    print_distribution("Train, без лексикону (loaded_language нейтральна):", train_a)
    print_distribution("Test, без лексикону:", test_a)

    plot_series = {"Train (без лексикону)": train_a, "Test (без лексикону)": test_a}

    if lexicon:
        train_b = class_series(train, lexicon)
        test_b = class_series(test, lexicon)
        print_distribution("Train, варіант B (з лексиконом):", train_b)
        print_distribution("Test, варіант B (з лексиконом):", test_b)

        print("\nTrain за мовою (варіант B):")
        table = pd.crosstab(train["lang"], train_b.map(config.ID_TO_SHORT_LABEL))
        print(table[[config.ID_TO_SHORT_LABEL[i] for i in range(config.NUM_CLASSES)]])

        plot_series = {"Train (варіант B)": train_b, "Test (варіант B)": test_b}

    chart_path = os.path.join(config.RESULTS_DIR, "eda_class_distribution.png")
    plot_distributions(plot_series, chart_path)
    print(f"\nГрафік збережено: {chart_path}")


if __name__ == "__main__":
    main()