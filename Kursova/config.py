"""
config.py
Central configuration for the propaganda detection project (UNLP 2025 dataset).

Contains: paths, text/model/training hyperparameters, class definitions,
technique-to-class mapping rules and explanation (highlighting) settings.
"""

import glob
import os

import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# The repository folder name may differ slightly, so it is found with a glob
_unlp_folders = glob.glob(os.path.join(BASE_DIR, "unlp-2025-shared-task*"))
if _unlp_folders:
    UNLP_BASE = _unlp_folders[0]
else:
    UNLP_BASE = os.path.join(BASE_DIR, "unlp-2025-shared-task")

TECHNIQUES_DIR = os.path.join(UNLP_BASE, "data", "techniques_classification")
SPAN_DIR = os.path.join(UNLP_BASE, "data", "span_detection")

# Both train.parquet files are identical (same ids, texts, techniques, spans),
# so the techniques one is used for everything.
TRAIN_PARQUET_PATH = os.path.join(TECHNIQUES_DIR, "train.parquet")

# Test set: solution.csv holds the labels, test.csv holds only id + content.
# Both Public and Private parts are used (5735 posts in total).
TECH_SOLUTION_CSV_PATH = os.path.join(TECHNIQUES_DIR, "solution.csv")
TECH_TEST_CSV_PATH = os.path.join(TECHNIQUES_DIR, "test.csv")
SPAN_SOLUTION_CSV_PATH = os.path.join(SPAN_DIR, "solution.csv")
SPAN_TEST_CSV_PATH = os.path.join(SPAN_DIR, "test.csv")

# Hate / abuse lexicon used by the class mapping rule (variant B).
# Candidates are generated from train spans, then reviewed by hand.
HATE_LEXICON_CANDIDATES_PATH = os.path.join(BASE_DIR, "hate_lexicon_candidates.txt")
HATE_LEXICON_PATH = os.path.join(BASE_DIR, "hate_lexicon.txt")

VOCAB_SAVE_PATH = os.path.join(SAVED_MODELS_DIR, "vocab.json")
TFIDF_MODEL_PATH = os.path.join(SAVED_MODELS_DIR, "tfidf_logreg.joblib")

# Names of all compared models (order is used in the results table)
MODEL_NAMES = ["tfidf_logreg", "lstm", "bilstm", "bilstm_attention"]
MODEL_DISPLAY_NAMES = {
    "tfidf_logreg": "TF-IDF + Logistic Regression",
    "lstm": "LSTM (unidirectional)",
    "bilstm": "BiLSTM",
    "bilstm_attention": "BiLSTM + Attention",
}
NEURAL_MODEL_NAMES = ["lstm", "bilstm", "bilstm_attention"]
MODEL_SAVE_PATHS = {
    name: os.path.join(SAVED_MODELS_DIR, f"{name}.pt") for name in NEURAL_MODEL_NAMES
}

# The main model used by the app and for the confusion matrix
MAIN_MODEL_NAME = "bilstm_attention"

# Output files of evaluate.py
RESULTS_TABLE_CSV_PATH = os.path.join(RESULTS_DIR, "model_comparison.csv")
RESULTS_TABLE_PNG_PATH = os.path.join(RESULTS_DIR, "model_comparison.png")
CONFUSION_MATRIX_PNG_PATH = os.path.join(RESULTS_DIR, "confusion_matrix.png")
TRAINING_HISTORY_PATH = os.path.join(RESULTS_DIR, "training_history.json")

# ---------------------------------------------------------------------------
# Reproducibility and device
# ---------------------------------------------------------------------------
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Text processing
# ---------------------------------------------------------------------------
MAX_VOCAB_SIZE = 25000
MAX_SEQUENCE_LENGTH = 256  # median post is ~415 chars, 75% are under ~760 chars
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_IDX = 0
UNK_IDX = 1

# Words are truncated to their first STEM_LENGTH letters before they are
# looked up in the vocabulary (merges inflected forms, reduces <unk>).
# Set to 0 to disable. Applies to the neural models and to TF-IDF.
STEM_LENGTH = 6

# Letters that exist only in Russian / only in Ukrainian (used to detect the
# language of test posts, because test.csv has no 'lang' column)
RU_ONLY_CHARS = "ыэъё"
UK_ONLY_CHARS = "іїєґ"

# ---------------------------------------------------------------------------
# Neural model hyperparameters (same architecture as the original project)
# ---------------------------------------------------------------------------
EMBEDDING_DIM = 64    # was 128 (v1)
HIDDEN_DIM = 128
NUM_LAYERS = 2
DROPOUT = 0.5         # was 0.3 (v1)

# ---------------------------------------------------------------------------
# TF-IDF + Logistic Regression baseline
# ---------------------------------------------------------------------------
TFIDF_MAX_FEATURES = 50000
TFIDF_NGRAM_RANGE = (1, 2)
LOGREG_C = 1.0
LOGREG_MAX_ITER = 1000

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
BATCH_SIZE = 32
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4          # L2 regularization in Adam (was 0 in v1)
EPOCHS = 40                  # upper limit, early stopping usually ends sooner
EARLY_STOPPING_PATIENCE = 5  # stop if validation macro-F1 does not improve
GRAD_CLIP_NORM = 1.0
VAL_SIZE = 0.15              # part of train.parquet used for validation
USE_CLASS_WEIGHTS = True

# ---------------------------------------------------------------------------
# Classes (4 classes: no propaganda + white / gray / black)
# ---------------------------------------------------------------------------
LABEL_TO_ID = {
    "none": 0,
    "white": 1,
    "gray": 2,
    "black": 3,
}
NUM_CLASSES = len(LABEL_TO_ID)

ID_TO_LABEL = {
    0: "Відсутність пропаганди",
    1: "Біла пропаганда",
    2: "Сіра пропаганда",
    3: "Чорна пропаганда",
}

# Short names for plots and tables
ID_TO_SHORT_LABEL = {
    0: "Відсутня",
    1: "Біла",
    2: "Сіра",
    3: "Чорна",
}

LABEL_DESCRIPTIONS = {
    0: "Маніпулятивних технік у тексті не виявлено.",
    1: "Біла пропаганда: позитивні узагальнення та піднесення духу (патріотичний тон) без прихованого тиску.",
    2: "Сіра пропаганда: вибіркові факти, сумніви, переклад стрілок, підміна тези, прийоми впливу на аудиторію.",
    3: "Чорна пропаганда: залякування, сіяння паніки та невизначеності, ворожа мова та дегуманізація.",
}

# ---------------------------------------------------------------------------
# Technique -> class mapping (the dataset has 10 techniques, not colors)
# ---------------------------------------------------------------------------
TECHNIQUES = [
    "straw_man",
    "appeal_to_fear",
    "fud",
    "bandwagon",
    "whataboutism",
    "loaded_language",
    "glittering_generalities",
    "euphoria",
    "cherry_picking",
    "cliche",
]

# Rule (variant B), the most severe level wins:
#   black: appeal_to_fear, fud, OR loaded_language whose spans contain
#          hate speech / insults / dehumanization (hate lexicon)
#   gray:  cherry_picking, bandwagon, cliche, whataboutism, straw_man,
#          and loaded_language without hate lexicon matches
#   white: euphoria, glittering_generalities
#   none:  no techniques at all
# loaded_language is "neutral": next to a white technique it does not make
# the post gray, but a post with ONLY loaded_language is gray.
WHITE_TECHNIQUES = {"euphoria", "glittering_generalities"}
GRAY_TECHNIQUES = {"cherry_picking", "bandwagon", "cliche", "whataboutism", "straw_man"}
BLACK_TECHNIQUES = {"appeal_to_fear", "fud"}
NEUTRAL_TECHNIQUE = "loaded_language"

# ---------------------------------------------------------------------------
# Explanation (highlighting of markers, black propaganda only)
# ---------------------------------------------------------------------------
# A token is highlighted by attention if its weight is at least this share
# of the maximum attention weight in the post
ATTENTION_REL_THRESHOLD = 0.9  # chosen on the validation split (see inference.py)
MAX_HIGHLIGHTS = 5
MIN_MARKER_LENGTH = 3  # minimum length of a highlighted word, in characters
