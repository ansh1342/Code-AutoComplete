import numpy as np
import re
from tensorflow.keras.preprocessing.text import Tokenizer


# 🔹 Load data
def load_data(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    return text


# 🔥 CLEAN TEXT (IMPORTANT)
def clean_text(text):
    # remove newlines
    text = text.replace("\n", " ")

    # remove multiple spaces
    text = re.sub(r"\s+", " ", text)

    return text


# 🔹 Tokenize
def tokenize_text(text):
    text = clean_text(text)

    tokenizer = Tokenizer(filters='', lower=False)
    tokenizer.fit_on_texts([text])

    sequences = tokenizer.texts_to_sequences([text])[0]

    return tokenizer, sequences


# 🔹 Create sequences
def create_sequences(sequences, seq_len=5):
    X = []
    y = []

    for i in range(seq_len, len(sequences)):
        X.append(sequences[i-seq_len:i])
        y.append(sequences[i])

    return np.array(X), np.array(y)