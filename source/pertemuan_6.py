import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report, confusion_matrix, roc_auc_score, roc_curve, precision_recall_curve

# --- 0. KONFIGURASI ---
FILE_INPUT = "dataset/processed_kelulusan.csv"
MODEL_OUTPUT = "rf_model.pkl"
RANDOM_STATE = 42
N_SPLITS_CV = 5
TEST_SIZE_TEMP = 0.3

if not os.path.exists(FILE_INPUT):
    print(f"ERROR: File {FILE_INPUT} tidak ditemukan.")
    exit()

# --- LANGKAH 1: MUAT DATA & SPLITTING (Pilihan A) ---
print("====================================")
print("STEP 1: MUAT DATA & SPLITTING")
print("====================================")

df = pd.read_csv(FILE_INPUT)
X = df.drop("Lulus", axis=1)
y = df["Lulus"]

# Split: 70/15/15
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=TEST_SIZE_TEMP, stratify=y, random_state=RANDOM_STATE
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
)
print(f"Dataset shapes: Train {X_train.shape}, Validation {X_val.shape}, Test {X_test.shape}")


# --- LANGKAH 2: PIPELINE & BASELINE RANDOM FOREST ---
print("\n====================================")
print("STEP 2: BASELINE RANDOM FOREST")
print("====================================")

# Ambil semua kolom numerik (karena semua fitur kita numerik)
num_cols = X_train.select_dtypes(include=np.number).columns

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), num_cols),
], remainder="drop")

# Model RF Baseline
rf = RandomForestClassifier(
    n_estimators=300, max_features="sqrt",
    class_weight="balanced", random_state=RANDOM_STATE
)

pipe_baseline = Pipeline([("pre", pre), ("clf", rf)])
pipe_baseline.fit(X_train, y_train)

y_val_pred_base = pipe_baseline.predict(X_val)
f1_base = f1_score(y_val, y_val_pred_base, average="macro")

print(f"Baseline RF — F1(val): {f1_base:.4f}")
print("\nClassification Report (Validation Set):")
print(classification_report(y_val, y_val_pred_base, digits=4))


# --- LANGKAH 3: VALIDASI SILANG (Cross-Validation) ---
print("\n====================================")
print("STEP 3: VALIDASI SILANG (CV)")
print("====================================")

skf = StratifiedKFold(n_splits=N_SPLITS_CV, shuffle=True, random_state=RANDOM_STATE)
scores = cross_val_score(pipe_baseline, X_train, y_train, cv=skf, scoring="f1_macro", n_jobs=-1)

print(f"CV F1-macro (train): {scores.mean():.4f} ± {scores.std():.4f}")


# --- LANGKAH 4: TUNING RINGKAS (GridSearch) ---
print("\n====================================")
print("STEP 4: TUNING RINGKAS (GridSearch)")
print("====================================")

# Tuning dua parameter: max_depth dan min_samples_split
param = {
    "clf__max_depth": [None, 12, 20], # Mengontrol kedalaman pohon
    "clf__min_samples_split": [2, 5]  # Mengontrol kompleksitas split
}

gs = GridSearchCV(pipe_baseline, param_grid=param, cv=skf,
                  scoring="f1_macro", n_jobs=-1, verbose=1)
gs.fit(X_train, y_train)

print("\n--- Hasil Tuning ---")
print("Best params:", gs.best_params_)
print(f"Best CV F1: {gs.best_score_:.4f}")

best_model = gs.best_estimator_
y_val_best = best_model.predict(X_val)
f1_best = f1_score(y_val, y_val_best, average="macro")

print(f"Best Tuned RF — F1(val): {f1_best:.4f}")
# Dalam kasus data sempurna, F1 terbaik akan tetap 1.0000


# --- LANGKAH 5: EVALUASI AKHIR (Test Set) ---
print("\n====================================")
print("STEP 5: EVALUASI AKHIR (Test Set)")
print("====================================")

final_model = best_model # Menggunakan model hasil tuning (karena performa 1.0000)

y_test_pred = final_model.predict(X_test)
final_f1_test = f1_score(y_test, y_test_pred, average="macro")

print(f"F1 MACRO (TEST SET): {final_f1_test:.4f}")
print("\nClassification Report (Test Set):")
print(classification_report(y_test, y_test_pred, digits=4))
print("\nConfusion Matrix (Test Set):")
print(confusion_matrix(y_test, y_test_pred))


# Visualisasi ROC-AUC dan PR Curve
if hasattr(final_model, "predict_proba"):
    y_test_proba = final_model.predict_proba(X_test)[:, 1]
    
    # ROC-AUC
    try:
        roc_auc = roc_auc_score(y_test, y_test_proba)
        print(f"\nROC-AUC (TEST SET): {roc_auc:.4f}")
        
        # Plot ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_test_proba)
        plt.figure(figsize=(6, 5)); 
        plt.plot(fpr, tpr, label=f'RF (AUC = {roc_auc:.2f})');
        plt.plot([0, 1], [0, 1], 'r--');
        plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC Curve (Test Set)");
        plt.legend();
        plt.tight_layout(); 
        plt.savefig("roc_test_rf.png", dpi=120)
        plt.show()

        # PR Curve
        prec, rec, _ = precision_recall_curve(y_test, y_test_proba)
        plt.figure(figsize=(6, 5)); 
        plt.plot(rec, prec, label='RF Model');
        plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("PR Curve (Test Set)");
        plt.legend();
        plt.tight_layout(); 
        plt.savefig("pr_test_rf.png", dpi=120)
        plt.show()
    except Exception as e:
        print(f"Gagal menghitung/membuat kurva ROC/PR: {e}")


# --- LANGKAH 6: PENTINGNYA FITUR (Feature Importance) ---
print("\n====================================")
print("STEP 6: PENTINGNYA FITUR")
print("====================================")

try:
    # Ambil Feature Importance dari model Random Forest (clf)
    importances = final_model.named_steps["clf"].feature_importances_
    
    # Dapatkan nama fitur yang diproses
    # Catatan: Kita hanya punya fitur numerik di sini, jadi ambil nama kolom asli
    feature_names = X_train.columns 
    
    top = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
    
    print("Top feature importance:")
    for name, val in top[:5]:
        print(f"  {name}: {val:.4f}")
        
except Exception as e:
    print("Feature importance tidak tersedia atau gagal diambil:", e)


# --- LANGKAH 7: SIMPAN MODEL ---
print("\n====================================")
print("STEP 7: SIMPAN MODEL")
print("====================================")
joblib.dump(final_model, MODEL_OUTPUT)
print(f"Model tersimpan sebagai {MODEL_OUTPUT}")


# --- LANGKAH 8: CEK INFERENCE LOKAL ---
print("\n====================================")
print("STEP 8: CEK INFERENCE LOKAL")
print("====================================")
try:
    mdl = joblib.load(MODEL_OUTPUT)
    
    # Mahasiswa fiktif yang cenderung Lulus
    sample_data = {
        "IPK": [3.4],
        "Jumlah_Absensi": [4],
        "Waktu_Belajar_Jam": [7],
        "Rasio_Absensi": [4/14],
        "IPK_x_Study": [3.4*7]
    }
    sample = pd.DataFrame(sample_data, columns=X_train.columns)
    
    prediction = int(mdl.predict(sample)[0])
    proba = mdl.predict_proba(sample)[0][1]

    print(f"Prediksi untuk sampel IPK 3.4: Lulus ({prediction})")
    print(f"Probabilitas Lulus: {proba:.4f}")
except Exception as e:
    print(f"Gagal melakukan cek inference lokal: {e}")