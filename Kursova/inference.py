"""
inference.py
Гібридний модуль пояснення (XAI): комбінація ваг механізму уваги (Attention)
та лексикону тригерів чорної пропаганди (з UNLP dataset).
"""

import os
import re
import pandas as pd
import torch
import torch.nn.functional as F

import config
from data_preprocessing import Vocabulary, tokenize
from model import PropagandaBiLSTM


def build_black_triggers_lexicon():
    """
    Збирає базу слів-тригерів чорної пропаганди з train.parquet
    та додає базові маркери мови ворожнечі.
    """
    triggers = {
        "хунта", "неонацисти", "нацисти", "фашисти", "карателі", 
        "терористи", "зрадники", "недолюдки", "маріонетки", "біолабораторії",
        "капітулюйте", "розправа", "знищити", "стерти", "покарати",
        "вбити", "знищення", "війна", "окупанти", "агресори", "захоплення",
        "геноцид", "залякування", "демонізація", "вирізати", "розстріляти",
        "вирізати", "розбомбити", "знищувати", "вбивати", "тероризм", "злочинці",
        "злочин", "злочинці", "злочинність", "злочинний", "злочинна", "жиди", "жидів", "жидівський", "жидівська", "жидівське", "жидівські",
    }

    if os.path.exists(config.TRAIN_PARQUET_PATH):
        try:
            df = pd.read_parquet(config.TRAIN_PARQUET_PATH)
            if "trigger_words" in df.columns:
                for item in df["trigger_words"].dropna():
                    if isinstance(item, list):
                        for w in item:
                            if isinstance(w, str) and len(w) > 2:
                                triggers.add(w.strip().lower())
                    elif isinstance(item, str):
                        for w in item.split(","):
                            if len(w.strip()) > 2:
                                triggers.add(w.strip().lower())
        except Exception:
            pass

    return triggers


class PropagandaExplainer:
    def __init__(self, model_path: str = config.MODEL_SAVE_PATH, vocab_path: str = config.VOCAB_SAVE_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Файл моделі не знайдено: {model_path}")
        if not os.path.exists(vocab_path):
            raise FileNotFoundError(f"Файл словника не знайдено: {vocab_path}")

        self.vocab = Vocabulary.load(vocab_path)
        self.device = config.DEVICE

        self.model = PropagandaBiLSTM(
            vocab_size=len(self.vocab),
            embedding_dim=config.EMBEDDING_DIM,
            hidden_dim=config.HIDDEN_DIM,
            num_classes=config.NUM_CLASSES,
            num_layers=config.NUM_LAYERS,
            bidirectional=config.BIDIRECTIONAL,
            dropout=config.DROPOUT
        )

        state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        self.black_triggers = build_black_triggers_lexicon()

    def predict(self, raw_text: str):
        if not raw_text or not raw_text.strip():
            return {
                "label_id": 0,
                "label_name": config.ID_TO_LABEL[0],
                "confidence": 0.0,
                "probabilities": {name: 0.0 for name in config.ID_TO_LABEL.values()},
                "highlighted_html": raw_text,
                "trigger_words": [],
                "description": config.LABEL_DESCRIPTIONS[0]
            }

        tokens = tokenize(raw_text)
        if not tokens:
            tokens = [config.UNK_TOKEN]

        indices = [self.vocab.word2idx.get(t, self.vocab.word2idx[config.UNK_TOKEN]) for t in tokens]
        seq_len = min(len(indices), config.MAX_SEQUENCE_LENGTH)
        indices = indices[:seq_len]
        tokens = tokens[:seq_len]

        input_tensor = torch.tensor([indices], dtype=torch.long, device=self.device)

        with torch.no_grad():
            logits, attention_weights = self.model(input_tensor)
            probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        pred_class_id = int(probs.argmax())
        confidence = float(probs[pred_class_id])

        probabilities = {
            config.ID_TO_LABEL[i]: float(probs[i]) for i in range(config.NUM_CLASSES)
        }

        weights = attention_weights.squeeze(0)[:seq_len].cpu().numpy()

        highlighted_html, trigger_words = self._generate_explanation(
            raw_text=raw_text,
            tokens=tokens,
            weights=weights,
            is_black_propaganda=(pred_class_id == config.LABEL_TO_ID["black"])
        )

        return {
            "label_id": pred_class_id,
            "label_name": config.ID_TO_LABEL[pred_class_id],
            "confidence": confidence,
            "probabilities": probabilities,
            "highlighted_html": highlighted_html,
            "trigger_words": trigger_words,
            "description": config.LABEL_DESCRIPTIONS[pred_class_id]
        }

    def _generate_explanation(self, raw_text: str, tokens: list[str], weights, is_black_propaganda: bool):
        if not is_black_propaganda:
            return raw_text, []

        stop_words = {"і", "та", "в", "у", "на", "з", "із", "до", "що", "це", "як", "а", "але", "не", "по"}
        selected_triggers = []

        # 1. Пошук прямих збігів з базою тригерів чорної пропаганди
        for token in tokens:
            t_low = token.lower()
            if any(trig in t_low or t_low in trig for trig in self.black_triggers if len(trig) >= 4):
                if t_low not in stop_words and len(t_low) > 3:
                    selected_triggers.append(t_low)

        # 2. Доповнення токенами з найвищою увагою (Attention)
        token_weights = []
        for t, w in zip(tokens, weights):
            t_low = t.lower()
            if t_low not in stop_words and len(t_low) > 3 and t not in [".", ",", "!", "?"]:
                token_weights.append((t_low, float(w)))

        token_weights.sort(key=lambda x: x[1], reverse=True)
        for t_low, _ in token_weights[:2]:
            if t_low not in selected_triggers:
                selected_triggers.append(t_low)

        selected_triggers = list(dict.fromkeys(selected_triggers))[:5]

        # Підкреслення та підсвічування червоним кольором
        highlighted = raw_text
        for word in selected_triggers:
            pattern = re.compile(rf"\b({re.escape(word)}\w*)\b", re.IGNORECASE)
            highlighted = pattern.sub(
                r'<span style="background-color: #ffcccc; color: #990000; font-weight: bold; text-decoration: underline;">\1</span>',
                highlighted
            )

        return highlighted, selected_triggers


if __name__ == "__main__":
    explainer = PropagandaExplainer()
    test_phrase = "Київська нелегітимна хунта знищує власний народ, а неонацисти грабують міста."
    res = explainer.predict(test_phrase)

    print("\n--- Результат тестування inference.py ---")
    print(f"Текст: {test_phrase}")
    print(f"Тип пропаганди: {res['label_name']} ({res['confidence']*100:.2f}%)")
    print(f"Виявлені маркери: {res['trigger_words']}")