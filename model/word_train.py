import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from utils.word_preprocessing import load_data, tokenize_text, create_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
import pickle


# 🔹 Load data
text = load_data("dataset/code_data.txt")
print("✅ Dataset loaded")

# 🔹 Tokenize
tokenizer, sequences = tokenize_text(text)

vocab_size = len(tokenizer.word_index) + 1
print("📊 Vocab Size:", vocab_size)

# 🔹 Create sequences
SEQ_LEN = 5
X, y = create_sequences(sequences, SEQ_LEN)

print("📊 Total samples:", X.shape[0])


# 🔹 Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Train:", X_train.shape[0], "| Test:", X_test.shape[0])


# 🔥 IMPROVED MODEL
model = Sequential()

model.add(Embedding(vocab_size, 128))
model.add(LSTM(200, return_sequences=True))
model.add(Dropout(0.2))
model.add(LSTM(150))
model.add(Dense(vocab_size, activation='softmax'))

model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.summary()


# 🔹 Early stopping (IMPORTANT)
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)


# 🔹 Train
model.fit(
    X_train, y_train,
    epochs=25,
    batch_size=64,
    validation_data=(X_test, y_test),
    callbacks=[early_stop],
    verbose=1
)


# 🔹 Evaluate
loss, acc = model.evaluate(X_test, y_test)
print("🔥 Final Accuracy:", acc)


# 🔹 Save model
model.save("model/word_model.keras")

# 🔹 Save tokenizer
with open("model/word_tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print("✅ Model and tokenizer saved successfully!")