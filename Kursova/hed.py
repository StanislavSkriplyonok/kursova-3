import ast
import glob
import os
from collections import Counter

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
repo_dir = glob.glob(os.path.join(BASE_DIR, "unlp-2025-shared-task*"))[0]
tech_dir = os.path.join(repo_dir, "data", "techniques_classification")
span_dir = os.path.join(repo_dir, "data", "span_detection")

TECHNIQUES = [
    "straw_man", "appeal_to_fear", "fud", "bandwagon", "whataboutism",
    "loaded_language", "glittering_generalities", "euphoria",
    "cherry_picking", "cliche",
]

WHITE = {"euphoria", "glittering_generalities"}
GRAY = {"cherry_picking", "bandwagon", "cliche", "whataboutism", "straw_man", "loaded_language"}
BLACK = {"appeal_to_fear", "fud"}
CLASS_NAMES = ["none", "white", "gray", "black"]

pd.set_option("display.width", 200)


def spans_to_list(value):
    """Convert a spans cell (numpy array of pairs) to a list of (start, end)."""
    if value is None:
        return []
    return [(int(s), int(e)) for s, e in value]

def techs_to_list(value):
    """Convert a techniques cell to a plain list (None means no techniques)."""
    if value is None:
        return []
    return [str(t) for t in value]

def preliminary_class(techs):
    """Preliminary 4-class rule: the most severe technique wins."""
    level = 0
    for t in techs:
        if t in BLACK:
            level = max(level, 3)
        elif t in GRAY:
            level = max(level, 2)
        elif t in WHITE:
            level = max(level, 1)
    return level


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


tr_t = pd.read_parquet(os.path.join(tech_dir, "train.parquet"))
tr_s = pd.read_parquet(os.path.join(span_dir, "train.parquet"))

# 1. Are the two train files the same?
section("1. Are both train.parquet files identical?")
techs_t = [techs_to_list(x) for x in tr_t["techniques"]]
techs_s = [techs_to_list(x) for x in tr_s["techniques"]]
spans_t = [spans_to_list(x) for x in tr_t["trigger_words"]]
spans_s = [spans_to_list(x) for x in tr_s["trigger_words"]]
print("same ids:       ", tr_t["id"].tolist() == tr_s["id"].tolist())
print("same content:   ", tr_t["content"].equals(tr_s["content"]))
print("same techniques:", techs_t == techs_s)
print("same spans:     ", spans_t == spans_s)

df = tr_t.copy()
df["techs"] = techs_t
df["spans"] = spans_t

# 2. Language and manipulation
section("2. Language and 'manipulative' flag")
print(df["lang"].value_counts())
print(df["manipulative"].value_counts())
print("manipulative == (has techniques):",
      (df["manipulative"] == (df["techs"].str.len() > 0)).all())
print("manipulative == (has spans):",
      (df["manipulative"] == (df["spans"].str.len() > 0)).all())

# 3. Techniques
section("3. Technique names and counts")
counter = Counter(t for lst in df["techs"] for t in lst)
print(pd.Series(counter).sort_values(ascending=False))
print("Unknown technique names:", [t for t in counter if t not in TECHNIQUES])
print("\nTechniques per post:")
print(df["techs"].str.len().value_counts().sort_index())

# 4. Spans
section("4. Spans")
n_spans = df["spans"].str.len()
print("Spans per post (describe):")
print(n_spans.describe())
span_lens = [e - s for sp in df["spans"] for s, e in sp]
print("\nSpan length in chars (describe):")
print(pd.Series(span_lens).describe())
print("\nText length in chars (describe):")
print(df["content"].str.len().describe())

# 5. Preliminary 4-class distribution
section("5. Preliminary 4-class distribution (current rule)")
df["cls"] = df["techs"].apply(preliminary_class)
print(df["cls"].map(dict(enumerate(CLASS_NAMES))).value_counts())
print("\nBy language:")
print(pd.crosstab(df["lang"], df["cls"].map(dict(enumerate(CLASS_NAMES)))))

# 6. Posts with only loaded_language: do the spans contain insults/hate?
section("6. Random posts with ONLY loaded_language (span texts)")
only_ll = df[df["techs"].apply(lambda t: t == ["loaded_language"])]
print("Count:", len(only_ll))
for _, row in only_ll.sample(8, random_state=1).iterrows():
    print("-" * 50)
    for s, e in row["spans"][:4]:
        print("  >", row["content"][s:e][:150].replace("\n", " "))

# 7. Solution files and test files
section("7. solution.csv / test.csv")
for name, folder in [("techniques", tech_dir), ("span", span_dir)]:
    sol = pd.read_csv(os.path.join(folder, "solution.csv"))
    test = pd.read_csv(os.path.join(folder, "test.csv"))
    print(f"\n[{name}] solution: {sol.shape}, test: {test.shape}")
    print("Usage:", sol["Usage"].value_counts().to_dict())
    print("ids match test.csv:", set(sol["id"]) == set(test["id"]))
    if name == "techniques":
        print(sol[TECHNIQUES].sum().sort_values(ascending=False))
        sol_t = sol
    else:
        parsed = sol["trigger_words"].apply(
            lambda v: ast.literal_eval(v) if isinstance(v, str) else []
        )
        print("posts with spans:", int((parsed.str.len() > 0).sum()))
        sol_s = sol

print("\nsolution ids identical in both folders:",
      sol_t["id"].tolist() == sol_s["id"].tolist())