import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# 🔹 Load model
model = load_model("model/word_model.keras")

with open("model/word_tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

print("✅ Model loaded successfully!")


SEQ_LEN = 5

# 🔹 Reverse mapping
index_to_word = {index: word for word, index in tokenizer.word_index.items()}


# 🔥 ML Prediction (Top-K + filtering)
def predict_next_words(text, top_k=5):
    tokens = text.split()

    seq = tokenizer.texts_to_sequences([tokens])[0]
    seq = seq[-SEQ_LEN:]
    seq = pad_sequences([seq], maxlen=SEQ_LEN)

    pred = model.predict(seq, verbose=0)[0]

    top_indices = pred.argsort()[-top_k:][::-1]

    suggestions = []

    for idx in top_indices:
        word = index_to_word.get(idx, "")

        # ❌ remove useless tokens
        if word.strip() == "":
            continue
        if len(word) <= 1:
            continue

        suggestions.append(word)

    return suggestions[:3]


# 🔥 HYBRID RULE + ML SYSTEM
def smart_suggestions(text):
    text = text.strip()
    words = text.split()

    # 🔥 RULE-BASED BOOST (VERY IMPORTANT)
    if text.endswith("for"):
        return ["i", "item", "num"]

    if text.endswith("in"):
        return ["range", "arr", "nums"]

    if text.endswith("def"):
        return ["function_name"]

    if text.endswith("if"):
        return ["x", "condition"]

    if text.endswith("print"):
        return ["(", "value"]

    if text.endswith("="):
        return ["0", "1", "value"]

    # 🔹 Otherwise ML
    return predict_next_words(text)


# 🔥 MAIN LOOP
while True:
    text = input("\nEnter code: ")

    if text.lower() == "exit":
        break

    suggestions = smart_suggestions(text)

    print("👉 Suggestions:", suggestions)