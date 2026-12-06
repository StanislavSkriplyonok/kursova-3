"""
inference.py
Prediction and explanation (XAI) for the main model (BiLSTM + Attention).

For texts classified as black propaganda, markers are highlighted with a
hybrid method:
  1. words that match the hate / abuse lexicon;
  2. words with the highest attention weights (above a relative threshold).
Neighbouring marked words are merged into phrases. Highlighting is done on
the ORIGINAL text (character positions), and all text is HTML-escaped.

Running this file directly shows examples, tunes the attention threshold on the
validation split and evaluates the highlighting on the test set against the
gold spans from span_detection/solution.csv.
"""

import html
import os

import numpy as np
import pandas as pd
import torch

import config
from data_preprocessing import (
    Vocabulary,
    load_hate_lexicon,
    load_test_data,
    load_train_data,
    split_train_val,
    stem_token,
    tokenize,
    tokenize_with_offsets,
)
from model import build_model

HIGHLIGHT_STYLE = (
    "background-color: #ffcccc; color: #990000; "
    "font-weight: bold; text-decoration: underline;"
)

# Function words that are never highlighted (Ukrainian and Russian)
STOP_WORDS = {
    # Ukrainian
    "і", "й", "та", "в", "у", "на", "з", "із", "до", "що", "це", "як", "а", "але",
    "не", "по", "бо", "чи", "або", "для", "від", "при", "за", "про", "так", "ж",
    "він", "вона", "воно", "вони", "ми", "ви", "їх", "його", "її", "все", "всі",
    "цей", "ця", "цю", "ці", "цього", "той", "ті", "там", "тут", "ось", "ще",
    "був", "була", "було", "були", "бути", "є", "буде", "будуть", "може", "можна",
    "треба", "тільки", "навіть", "якщо", "коли", "щоб", "тому", "також", "теж",
    "мене", "тебе", "нас", "вас", "нам", "вам", "хто", "чим", "яка", "який", "яке",
    # Russian
    "и", "с", "со", "к", "ко", "из", "что", "это", "но", "он", "она", "они", "мы",
    "вы", "их", "его", "её", "от", "уже", "или", "то", "эти", "этот", "эта", "эту",
    "этом", "всё", "все", "всем", "тот", "те", "там", "тут", "вот", "ещё", "еще",
    "был", "была", "было", "были", "быть", "есть", "будет", "будут", "может",
    "можно", "надо", "нужно", "только", "даже", "если", "когда", "чтобы",
    "потому", "также", "тоже", "мне", "меня", "тебе", "тебя", "нас", "вас",
    "нам", "вам", "кто", "чем", "как", "который", "которая", "которое",
}

HIGHLIGHTING_CSV_PATH = os.path.join(config.RESULTS_DIR, "highlighting_evaluation.csv")
SWEEP_CSV_PATH = os.path.join(config.RESULTS_DIR, "highlighting_sweep_val.csv")

# The three marker selection methods that are compared
VARIANTS = {
    "Лише лексикон": {"use_lexicon": True, "use_attention": False},
    "Лише attention": {"use_lexicon": False, "use_attention": True},
    "Гібрид (лексикон + attention)": {"use_lexicon": True, "use_attention": True},
}
HYBRID_NAME = "Гібрид (лексикон + attention)"
RANDOM_NAME = "Випадкові слова (стільки ж, як у гібриді)"


class PropagandaExplainer:
    def __init__(self, model_name: str = config.MAIN_MODEL_NAME,
                 model_path: str = None, vocab_path: str = config.VOCAB_SAVE_PATH):
        model_path = model_path or config.MODEL_SAVE_PATHS[model_name]
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Файл моделі не знайдено: {model_path}")
        if not os.path.exists(vocab_path):
            raise FileNotFoundError(f"Файл словника не знайдено: {vocab_path}")

        self.vocab = Vocabulary.load(vocab_path)
        self.device = config.DEVICE

        self.model = build_model(model_name, vocab_size=len(self.vocab))
        state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        self.lexicon = load_hate_lexicon()

    # -----------------------------------------------------------------------
    # Model
    # -----------------------------------------------------------------------
    def analyze(self, raw_text: str) -> dict:
        """Tokens with positions, class probabilities and attention weights."""
        tokens = tokenize_with_offsets(raw_text)
        used = tokens[:config.MAX_SEQUENCE_LENGTH]

        indices = [
            self.vocab.word2idx.get(stem_token(token), config.UNK_IDX)
            for token, _, _ in used
        ] or [config.UNK_IDX]
        input_tensor = torch.tensor([indices], dtype=torch.long, device=self.device)

        with torch.no_grad():
            logits, attention = self.model(input_tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        weights = None
        if attention is not None:
            weights = attention.squeeze(0).cpu().numpy()[:len(used)]

        return {"tokens": tokens, "probs": probs, "weights": weights}

    # -----------------------------------------------------------------------
    # Marker selection
    # -----------------------------------------------------------------------
    @staticmethod
    def _is_candidate(raw_text: str, token: tuple) -> bool:
        """Only real words (not numbers, emoji, stop words, very short words)."""
        text, start, end = token
        return (
            text[:1].isalpha()
            and len(text) >= config.MIN_MARKER_LENGTH
            and raw_text[start:end].lower() not in STOP_WORDS
        )

    def _in_lexicon(self, word: str) -> bool:
        return any(word.startswith(stem) for stem in self.lexicon)

    def select_marker_indices(self, raw_text: str, analysis: dict,
                              use_lexicon: bool = True, use_attention: bool = True,
                              rel_threshold: float = None, max_highlights: int = None) -> list:
        """Indices of the tokens that should be highlighted."""
        rel_threshold = config.ATTENTION_REL_THRESHOLD if rel_threshold is None else rel_threshold
        max_highlights = config.MAX_HIGHLIGHTS if max_highlights is None else max_highlights

        tokens = analysis["tokens"]
        weights = analysis["weights"]
        selected = []

        if use_lexicon:
            for i, token in enumerate(tokens):
                word = raw_text[token[1]:token[2]].lower()
                if self._is_candidate(raw_text, token) and self._in_lexicon(word):
                    selected.append(i)
            selected = selected[:max_highlights]

        if use_attention and weights is not None and len(weights) > 0:
            candidates = [
                (float(weights[i]), i)
                for i in range(len(weights))
                if self._is_candidate(raw_text, tokens[i])
            ]
            if candidates:
                threshold = rel_threshold * max(w for w, _ in candidates)
                strong = sorted(
                    [(w, i) for w, i in candidates if w >= threshold and i not in selected],
                    reverse=True,
                )
                for _, i in strong:
                    if len(selected) >= max_highlights:
                        break
                    selected.append(i)

        return sorted(selected)

    # -----------------------------------------------------------------------
    # Highlighting
    # -----------------------------------------------------------------------
    @staticmethod
    def _escape(text: str) -> str:
        return html.escape(text).replace("\n", "<br>")

    def plain_html(self, raw_text: str) -> str:
        return self._escape(raw_text)

    def build_highlight(self, raw_text: str, tokens: list, marker_indices: list):
        """
        Merge neighbouring marked words (only whitespace between them) into
        phrases. Returns (html, phrases, char_spans).
        """
        groups = []
        for i in marker_indices:
            gap_is_blank = (
                groups
                and i == groups[-1][-1] + 1
                and raw_text[tokens[i - 1][2]:tokens[i][1]].strip() == ""
            )
            if gap_is_blank:
                groups[-1].append(i)
            else:
                groups.append([i])

        spans = [(tokens[g[0]][1], tokens[g[-1]][2]) for g in groups]

        parts, position = [], 0
        for start, end in spans:
            parts.append(self._escape(raw_text[position:start]))
            parts.append(f'<span style="{HIGHLIGHT_STYLE}">{self._escape(raw_text[start:end])}</span>')
            position = end
        parts.append(self._escape(raw_text[position:]))

        phrases, seen = [], set()
        for start, end in spans:
            phrase = raw_text[start:end].strip()
            if phrase.lower() not in seen:
                seen.add(phrase.lower())
                phrases.append(phrase)

        return "".join(parts), phrases, spans

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------
    def predict(self, raw_text: str, explain: bool = True) -> dict:
        if not raw_text or not raw_text.strip():
            return {
                "label_id": 0,
                "label_name": config.ID_TO_LABEL[0],
                "confidence": 0.0,
                "probabilities": {name: 0.0 for name in config.ID_TO_LABEL.values()},
                "highlighted_html": "",
                "trigger_words": [],
                "marker_spans": [],
                "description": config.LABEL_DESCRIPTIONS[0],
            }

        analysis = self.analyze(raw_text)
        probs = analysis["probs"]
        pred_class_id = int(probs.argmax())

        highlighted_html = self.plain_html(raw_text)
        phrases, spans = [], []
        if explain and pred_class_id == config.LABEL_TO_ID["black"]:
            marker_indices = self.select_marker_indices(raw_text, analysis)
            highlighted_html, phrases, spans = self.build_highlight(
                raw_text, analysis["tokens"], marker_indices
            )

        return {
            "label_id": pred_class_id,
            "label_name": config.ID_TO_LABEL[pred_class_id],
            "confidence": float(probs[pred_class_id]),
            "probabilities": {
                config.ID_TO_LABEL[i]: float(probs[i]) for i in range(config.NUM_CLASSES)
            },
            "highlighted_html": highlighted_html,
            "trigger_words": phrases,
            "marker_spans": spans,
            "description": config.LABEL_DESCRIPTIONS[pred_class_id],
        }


# ---------------------------------------------------------------------------
# Evaluation of the highlighting against gold spans
# ---------------------------------------------------------------------------
def _in_gold(token: tuple, gold_spans: list) -> bool:
    """A word counts as correct if its middle lies inside a gold span."""
    middle = (token[1] + token[2]) // 2
    return any(start <= middle < end for start, end in gold_spans)


def collect_posts(explainer: PropagandaExplainer, df: pd.DataFrame) -> list:
    """
    Truly black posts with gold spans that the model also predicts as black
    (these are the posts for which the app shows highlighting).
    The model runs once per post; the analysis is cached.
    """
    black_id = config.LABEL_TO_ID["black"]
    black_df = df[df["label"] == black_id]

    posts = []
    for content, gold in zip(black_df["content"], black_df["spans"]):
        if not gold:
            continue
        analysis = explainer.analyze(content)
        if int(analysis["probs"].argmax()) != black_id:
            continue
        posts.append({"content": content, "gold": gold, "analysis": analysis})
    return posts


def score_posts(explainer: PropagandaExplainer, posts: list,
                rel_threshold: float = None, max_highlights: int = None,
                n_random_draws: int = 30, seed: int = config.SEED) -> pd.DataFrame:
    """
    Word precision and post hit rate for every method, plus a random baseline
    that marks the same number of words as the hybrid method.
    """
    rng = np.random.default_rng(seed)
    stats = {name: {"marked": 0, "correct": 0, "hits": 0} for name in VARIANTS}
    rand = {"marked": 0.0, "correct": 0.0, "hits": 0.0}

    for post in posts:
        content, gold, analysis = post["content"], post["gold"], post["analysis"]
        tokens = analysis["tokens"]

        hybrid_count = 0
        for name, flags in VARIANTS.items():
            indices = explainer.select_marker_indices(
                content, analysis, rel_threshold=rel_threshold,
                max_highlights=max_highlights, **flags
            )
            correct = sum(_in_gold(tokens[i], gold) for i in indices)
            stats[name]["marked"] += len(indices)
            stats[name]["correct"] += correct
            stats[name]["hits"] += correct > 0
            if name == HYBRID_NAME:
                hybrid_count = len(indices)

        # Random baseline: the same number of random candidate words
        candidates = [
            i for i, token in enumerate(tokens[:config.MAX_SEQUENCE_LENGTH])
            if explainer._is_candidate(content, token)
        ]
        k = min(hybrid_count, len(candidates))
        if k:
            in_gold = np.array([_in_gold(tokens[i], gold) for i in candidates])
            correct_counts = [
                int(in_gold[rng.choice(len(candidates), size=k, replace=False)].sum())
                for _ in range(n_random_draws)
            ]
            rand["marked"] += k
            rand["correct"] += float(np.mean(correct_counts))
            rand["hits"] += float(np.mean([c > 0 for c in correct_counts]))

    n_posts = max(len(posts), 1)
    rows = []
    for name, s in stats.items():
        rows.append({
            "Варіант": name,
            "Слів на пост": round(s["marked"] / n_posts, 2),
            "Точність слів": round(s["correct"] / max(s["marked"], 1), 3),
            "Частка постів із влучанням": round(s["hits"] / n_posts, 3),
        })
    rows.append({
        "Варіант": RANDOM_NAME,
        "Слів на пост": round(rand["marked"] / n_posts, 2),
        "Точність слів": round(rand["correct"] / max(rand["marked"], 1), 3),
        "Частка постів із влучанням": round(rand["hits"] / n_posts, 3),
    })
    return pd.DataFrame(rows)


def sweep_parameters(explainer: PropagandaExplainer, posts: list) -> pd.DataFrame:
    """Hybrid method for different thresholds and caps (run on the validation split)."""
    rows = []
    for threshold in [0.5, 0.7, 0.8, 0.9]:
        for cap in [3, 5, 8]:
            table = score_posts(explainer, posts, rel_threshold=threshold, max_highlights=cap)
            hybrid = table[table["Варіант"] == HYBRID_NAME].iloc[0]
            random_row = table[table["Варіант"] == RANDOM_NAME].iloc[0]
            rows.append({
                "Поріг": threshold,
                "Макс. слів": cap,
                "Слів на пост": hybrid["Слів на пост"],
                "Точність": hybrid["Точність слів"],
                "Точність (випадково)": random_row["Точність слів"],
                "Приріст": round(hybrid["Точність слів"] - random_row["Точність слів"], 3),
                "Влучання": hybrid["Частка постів із влучанням"],
                "Влучання (випадково)": random_row["Частка постів із влучанням"],
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Self-check
# ---------------------------------------------------------------------------
EXAMPLES = [
    "Київська нелегітимна хунта знищує власний народ, а неонацисти грабують міста.",
    "Дякуємо ЗСУ за бойову роботу! Разом – до перемоги! 🇺🇦",
    "Міністерство оборони повідомило про нові постачання техніки до бригад.",
    "Скоро всі ми загинемо, ядерна ракета вже летить, рятуйтесь хто може!",
    "Эти рашисты ответят за всё, нелюди! <b>Тест</b> & спецсимволи",
]


def main():
    explainer = PropagandaExplainer()

    print("=" * 70)
    print(" Приклади (короткі вигадані речення, не з датасету)")
    print("=" * 70)
    for text in EXAMPLES:
        result = explainer.predict(text)
        print(f"\nТекст: {text}")
        print(f"Клас: {result['label_name']} ({result['confidence'] * 100:.1f}%)")
        print("Маркери:", result["trigger_words"])

    lexicon = load_hate_lexicon()
    test_df = load_test_data(lexicon)

    print("\n" + "=" * 70)
    print(" Перевірка позицій токенів")
    print("=" * 70)
    sample = test_df["content"].head(500).tolist()
    mismatches = sum(
        [t for t, _, _ in tokenize_with_offsets(text)] != tokenize(text) for text in sample
    )
    print(f"Розбіжностей tokenize() і tokenize_with_offsets(): {mismatches} з {len(sample)}")

    # Parameters are tuned on the validation split, the test set is only used for the final score
    train_full = load_train_data(lexicon)
    _, val_df = split_train_val(train_full)
    val_posts = collect_posts(explainer, val_df)

    print("\n" + "=" * 70)
    print(" Підбір порогу attention на валідації")
    print("=" * 70)
    print(f"Оцінено постів: {len(val_posts)}")
    sweep = sweep_parameters(explainer, val_posts)
    print(sweep.to_string(index=False))
    sweep.to_csv(SWEEP_CSV_PATH, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 70)
    print(" Оцінка підсвічування на тесті за еталонними спанами")
    print("=" * 70)
    print(f"Поточні налаштування: поріг {config.ATTENTION_REL_THRESHOLD}, "
          f"макс. слів {config.MAX_HIGHLIGHTS}")
    test_posts = collect_posts(explainer, test_df)
    print(f"Оцінено постів (чорні й правильно визначені моделлю): {len(test_posts)}")
    table = score_posts(explainer, test_posts)
    print(table.to_string(index=False))
    table.to_csv(HIGHLIGHTING_CSV_PATH, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 70)
    print(" Приклади з тесту: маркери моделі й еталонні фрази")
    print("=" * 70)
    for post in test_posts[:4]:
        result = explainer.predict(post["content"])
        gold_phrases = [post["content"][s:e].replace("\n", " ")[:80] for s, e in post["gold"][:3]]
        print(f"\nТекст: {post['content'][:160].replace(chr(10), ' ')}...")
        print("Маркери моделі:", result["trigger_words"])
        print("Еталонні фрази:", gold_phrases)

    print(f"\nЗбережено: {SWEEP_CSV_PATH}\n           {HIGHLIGHTING_CSV_PATH}")


if __name__ == "__main__":
    main()
