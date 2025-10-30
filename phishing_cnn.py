# ==============================
# 1. Import Libraries
# ==============================
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Conv1D, MaxPooling1D, Dropout, BatchNormalization, Dense, Flatten
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping


# ==============================
# 2. Load and Preprocess Dataset
# ==============================
phish = pd.read_csv("data/openphish.txt", names=["url"])
phish["label"] = 1  # phishing

alexa = pd.read_csv("data/alexa.csv", names=["url"])
alexa["label"] = 0  # legitimate

# Combine datasets
df = pd.concat([phish, alexa], axis=0).drop_duplicates().sample(frac=1).reset_index(drop=True)

# Tokenize URLs (character-level)
tokenizer = Tokenizer(char_level=True)
tokenizer.fit_on_texts(df["url"])

X = tokenizer.texts_to_sequences(df["url"])
X = pad_sequences(X, maxlen=200)  # fix length

y = df["label"].values

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# ==============================
# 3. Define CNN Model
# ==============================
model = Sequential([
    Embedding(input_dim=len(tokenizer.word_index)+1, output_dim=32, input_length=200),
    Conv1D(64, 5, activation="relu"),
    MaxPooling1D(pool_size=2),
    BatchNormalization(),
    Dropout(0.3),

    Conv1D(128, 5, activation="relu"),
    MaxPooling1D(pool_size=2),
    BatchNormalization(),
    Dropout(0.3),

    Flatten(),
    Dense(64, activation="relu"),
    Dropout(0.3),
    Dense(1, activation="sigmoid")
])

model.compile(optimizer=Adam(learning_rate=0.001),
              loss="binary_crossentropy",
              metrics=["accuracy"])

early_stop = EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)


# ==============================
# 4. Train Model
# ==============================
history = model.fit(X_train, y_train,
                    validation_split=0.2,
                    epochs=20,
                    batch_size=64,
                    callbacks=[early_stop])


# ==============================
# 5. Evaluate Model
# ==============================
y_pred = (model.predict(X_test) > 0.5).astype("int32")

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1-Score:", f1_score(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.savefig("results/confusion_matrix.png")
plt.show()

# Training vs Validation Accuracy
plt.plot(history.history["accuracy"], label="train_acc")
plt.plot(history.history["val_accuracy"], label="val_acc")
plt.legend()
plt.title("Training vs Validation Accuracy")
plt.savefig("results/accuracy_loss.png")
plt.show()


# ==============================
# 6. Demo Function
# ==============================
def check_url(url):
    seq = tokenizer.texts_to_sequences([url])
    seq = pad_sequences(seq, maxlen=200)
    pred = model.predict(seq)[0][0]
    return "Phishing" if pred > 0.5 else "Legitimate"

print(check_url("http://secure-login-paypal.com"))
print(check_url("http://www.google.com"))
