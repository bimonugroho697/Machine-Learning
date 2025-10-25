import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, classification_report, confusion_matrix, roc_auc_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
from tensorflow.keras.callbacks import EarlyStopping

# --- 0. KONFIGURASI ---
FILE_INPUT = "dataset/processed_kelulusan.csv"
RANDOM_STATE = 42
TEST_SIZE_TEMP = 0.3
LR_ADAM = 1e-3
EPOCHS = 100
BATCH_SIZE = 32
PATIENCE_ES = 10

# Pastikan reproducibility
tf.random.set_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

if not os.path.exists(FILE_INPUT):
    print(f"ERROR: File {FILE_INPUT} tidak ditemukan.")
    exit()

# --- LANGKAH 1: SIAPKAN DATA & SCALING ---
print("====================================")
print("STEP 1: SIAPKAN DATA & SCALING")
print("====================================")

df = pd.read_csv(FILE_INPUT)
X = df.drop("Lulus", axis=1)
y = df["Lulus"]

# Wajib: Scaling data untuk stabilitas training ANN
sc = StandardScaler()
Xs = sc.fit_transform(X) # Xs = X Scaled (Data sudah di-scale)

# Split: 70/15/15
X_train, X_temp, y_train, y_temp = train_test_split(
    Xs, y, test_size=TEST_SIZE_TEMP, stratify=y, random_state=RANDOM_STATE
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
)
print(f"Dataset shapes: Train {X_train.shape}, Validation {X_val.shape}, Test {X_test.shape}")


# --- LANGKAH 2: BANGUN MODEL ANN ---
print("\n====================================")
print("STEP 2: BANGUN MODEL ANN (MLP Biner)")
print("====================================")

input_shape = X_train.shape[1]

# Arsitektur MLP Sederhana
model = Sequential([
    layers.Input(shape=(input_shape,)),
    layers.Dense(32, activation="relu", name="Hidden_1"), # 32 neuron, ReLU
    layers.Dropout(0.3, name="Dropout_1"),              # Regularisasi
    layers.Dense(16, activation="relu", name="Hidden_2"), # 16 neuron, ReLU
    layers.Dense(1, activation="sigmoid", name="Output")  # Output Biner (0 atau 1)
])

# Kompilasi Model
model.compile(optimizer=keras.optimizers.Adam(learning_rate=LR_ADAM),
              loss="binary_crossentropy",
              metrics=["accuracy","AUC"])
model.summary()


# --- LANGKAH 3: TRAINING DENGAN EARLY STOPPING ---
print("\n====================================")
print("STEP 3: TRAINING DENGAN EARLY STOPPING")
print("====================================")

es = EarlyStopping(
    monitor="val_loss", 
    patience=PATIENCE_ES, 
    restore_best_weights=True,
    verbose=0 # Atur ke 1 jika ingin melihat progress per epoch
)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS, 
    batch_size=BATCH_SIZE,
    callbacks=[es], 
    verbose=1 # Menampilkan progress training
)
print(f"\nTraining selesai setelah {len(history.history['loss'])} epochs.")


# --- LANGKAH 4: EVALUASI DI TEST SET ---
print("\n====================================")
print("STEP 4: EVALUASI DI TEST SET")
print("====================================")

# Evaluasi metrik dasar
loss, acc, auc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Loss: {loss:.4f}, Test Acc: {acc:.4f}, Test AUC: {auc:.4f}")

# Prediksi Probabilitas & Prediksi Biner
y_proba = model.predict(X_test).ravel()
y_pred = (y_proba >= 0.5).astype(int)

# Hitung F1 Score
f1_test = f1_score(y_test, y_pred, average="macro")

print(f"\nTest F1-Macro: {f1_test:.4f}")
print("\nConfusion Matrix (Test Set):")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report (Test Set):")
print(classification_report(y_test, y_pred, digits=4))


# --- LANGKAH 5: VISUALISASI LEARNING CURVE ---
print("\n====================================")
print("STEP 5: VISUALISASI LEARNING CURVE")
print("====================================")

plt.figure(figsize=(10, 5))
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend()
plt.title("Learning Curve (Loss)")
plt.tight_layout(); 
plt.savefig("learning_curve_ann.png", dpi=120)
plt.show()


# --- LANGKAH 6: EKSPERIMEN (Contoh SGD) ---
print("\n====================================")
print("STEP 6: EKSPERIMEN (SGD vs ADAM)")
print("====================================")

# Reset seed sebelum eksperimen baru
tf.random.set_seed(RANDOM_STATE + 1) # Gunakan seed berbeda untuk eksperimen

model_sgd = Sequential([
    layers.Input(shape=(input_shape,)),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(16, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])

# Menggunakan SGD dengan Learning Rate yang lebih kecil
model_sgd.compile(optimizer=keras.optimizers.SGD(learning_rate=1e-4, momentum=0.9), 
                  loss="binary_crossentropy", 
                  metrics=["AUC"])

history_sgd = model_sgd.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100, batch_size=32,
    callbacks=[es], verbose=0
)

loss_sgd, auc_sgd = model_sgd.evaluate(X_test, y_test, verbose=0)

print(f"Hasil Eksperimen SGD+Momentum (LR 1e-4):")
print(f"  Test AUC: {auc_sgd:.4f}")
print("Kesimpulan: Adam (LR 1e-3) biasanya lebih cepat dan stabil untuk memulai.")