"""
config.py
Конфигурация проекта с прямыми путями к UNLP 2025 Shared Task.
"""

import os
import glob
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
os.makedirs(SAVED_MODELS_DIR, exist_ok=True)

unlp_folders = glob.glob(os.path.join(BASE_DIR, "unlp-2025-shared-task*"))
if unlp_folders:
    UNLP_BASE = unlp_folders[0]
else:
    UNLP_BASE = os.path.join(BASE_DIR, "unlp-2025-shared-task")

TECHNIQUES_DIR = os.path.join(UNLP_BASE, "data", "techniques_classification")
TRAIN_PARQUET_PATH = os.path.join(TECHNIQUES_DIR, "train.parquet")
SOLUTION_CSV_PATH = os.path.join(TECHNIQUES_DIR, "solution.csv")

MODEL_SAVE_PATH = os.path.join(SAVED_MODELS_DIR, "bilstm_attention_propaganda.pt")
VOCAB_SAVE_PATH = os.path.join(SAVED_MODELS_DIR, "vocab.json")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MAX_VOCAB_SIZE = 25000
MAX_SEQUENCE_LENGTH = 128
UNK_TOKEN = "<unk>"
PAD_TOKEN = "<pad>"

EMBEDDING_DIM = 128
HIDDEN_DIM = 128
NUM_LAYERS = 2
BIDIRECTIONAL = True
DROPOUT = 0.3
NUM_CLASSES = 3

BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 8

LABEL_TO_ID = {
    "white": 0,
    "gray": 1,
    "black": 2
}

ID_TO_LABEL = {
    0: "Біла пропаганда",
    1: "Сіра пропаганда",
    2: "Чорна пропаганда"
}

LABEL_DESCRIPTIONS = {
    0: "Офіційне або нейтральне інформування без агресивних маніпуляцій.",
    1: "Сіра пропаганда: перекручування фактів, сумніви, вибіркове висвітлення або чутки.",
    2: "Чорна пропаганда: пряма мова ворожнечі, наклеп, залякування та агресивні фальсифікації."
}

ATTENTION_THRESHOLD = 0.04