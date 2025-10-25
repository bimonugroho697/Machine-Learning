import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC # Support Vector Machine (Model Alternatif 2)
from sklearn.metrics import f1_score, classification_report, confusion_matrix, roc_auc_score, roc_curve

# --- 0. KONFIGURASI ---
FILE_INPUT = "dataset/processed_kelulusan.csv"
MODEL_OUTPUT = "model.pkl"
RANDOM_STATE = 42
TEST_SIZE_TEMP = 0.3
N_SPLITS_CV = 5 # K-Fold splits

if not os.path.exists(FILE_INPUT):
    print(f"ERROR: File {FILE_INPUT} tidak ditemukan.")
    print("Pastikan Anda sudah menjalankan P4 dan memiliki processed_kelulusan.csv di folder dataset/.")
else:
    # --- LANGKAH 1: MUAT DATA & SPLITTING ---
    print("====================================")
    print("STEP 1: MUAT DATA & SPLITTING")
    print("====================================")

    df = pd.read_csv(FILE_INPUT)
    X = df.drop("Lulus", axis=1)
    y = df["Lulus"]

    # Split Train (70%), Temp (30%)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=TEST_SIZE_TEMP, stratify=y, random_state=RANDOM_STATE)
    # Split Temp menjadi Validation (15%), Test (15%)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=RANDOM_STATE)

    print(f"Dataset shapes: Train {X_train.shape}, Validation {X_val.shape}, Test {X_test.shape}")

    # --- SETUP PIPELINE PREPROCESSING ---
    num_cols = X_train.select_dtypes(include=np.number).columns

    preprocessor = ColumnTransformer([
        # Imputasi median untuk missing value (walau saat ini tidak ada), lalu Scaling.
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_cols),
    ], remainder="drop")


    # --- LANGKAH 2: BASELINE MODEL (LOGISTIC REGRESSION) ---
    print("\n====================================")
    print("STEP 2: BASELINE MODEL (LOGISTIC REGRESSION)")
    print("====================================")

    logreg = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)
    pipe_lr = Pipeline([("pre", preprocessor), ("clf", logreg)])

    # Training & Validasi Awal
    pipe_lr.fit(X_train, y_train)
    y_val_pred_lr = pipe_lr.predict(X_val)
    f1_lr = f1_score(y_val, y_val_pred_lr, average="macro")

    print(f"Baseline (LogReg) F1(val): {f1_lr:.4f}")
    print("\nClassification Report (Validation Set):")
    print(classification_report(y_val, y_val_pred_lr, digits=4))


    # --- LANGKAH 3: MODEL ALTERNATIF 1 & 2 ---
    print("\n====================================")
    print("STEP 3: MODEL ALTERNATIF (RF & SVM)")
    print("====================================")

    # Model Alternatif 1: Random Forest (RF)
    rf = RandomForestClassifier(n_estimators=300, max_features="sqrt", 
                                class_weight="balanced", random_state=RANDOM_STATE)
    pipe_rf = Pipeline([("pre", preprocessor), ("clf", rf)])
    pipe_rf.fit(X_train, y_train)
    y_val_pred_rf = pipe_rf.predict(X_val)
    f1_rf = f1_score(y_val, y_val_pred_rf, average="macro")
    print(f"RandomForest F1(val): {f1_rf:.4f}")

    # Model Alternatif 2: Support Vector Machine (SVC)
    # SVC membutuhkan waktu training lebih lama dan scaling, tetapi kuat untuk pemisahan non-linear.
    svc = SVC(kernel='linear', class_weight='balanced', random_state=RANDOM_STATE, probability=True)
    pipe_svc = Pipeline([("pre", preprocessor), ("clf", svc)])
    pipe_svc.fit(X_train, y_train)
    y_val_pred_svc = pipe_svc.predict(X_val)
    f1_svc = f1_score(y_val, y_val_pred_svc, average="macro")
    print(f"SVC (linear) F1(val): {f1_svc:.4f}")
    
    # Pilih model terbaik sementara berdasarkan F1 Validation
    best_temp_model_name = "LogReg" if f1_lr >= max(f1_rf, f1_svc) else ("RandomForest" if f1_rf >= f1_svc else "SVC")
    best_pipe_temp = pipe_lr if best_temp_model_name == "LogReg" else (pipe_rf if best_temp_model_name == "RandomForest" else pipe_svc)
    print(f"\nModel terbaik sementara untuk tuning: {best_temp_model_name}")

    
    # --- LANGKAH 4: VALIDASI SILANG & TUNING RINGKAS (Random Forest) ---
    print("\n====================================")
    print("STEP 4: VALIDASI SILANG & TUNING (Random Forest)")
    print("====================================")
    
    # Melakukan tuning pada model Random Forest
    skf = StratifiedKFold(n_splits=N_SPLITS_CV, shuffle=True, random_state=RANDOM_STATE)
    
    param_rf = {
      # Tuning minimal satu hyperparameter (max_depth)
      "clf__max_depth": [None, 8, 15], 
      "clf__min_samples_split": [2, 5]
    }
    
    # GridSearchCV pada Random Forest
    gs_rf = GridSearchCV(pipe_rf, param_grid=param_rf, cv=skf, 
                     scoring="f1_macro", n_jobs=-1, verbose=1)
    
    gs_rf.fit(X_train, y_train)
    
    print("\n--- Hasil Tuning RF ---")
    print("Best params:", gs_rf.best_params_)
    print(f"Best CV F1: {gs_rf.best_score_:.4f}")

    best_rf = gs_rf.best_estimator_
    y_val_best_rf = best_rf.predict(X_val)
    f1_best_rf = f1_score(y_val, y_val_best_rf, average="macro")
    print(f"Best Tuned RF F1(val): {f1_best_rf:.4f}")
    
    # Menentukan model final setelah tuning
    if f1_best_rf > f1_lr:
        final_model = best_rf
        final_model_name = "Tuned Random Forest"
    else:
        final_model = pipe_lr
        final_model_name = "Baseline Logistic Regression"
        
    print(f"\nMODEL FINAL DIPILIH: {final_model_name}")


    # --- LANGKAH 5: EVALUASI AKHIR (TEST SET) ---
    print("\n====================================")
    print("STEP 5: EVALUASI AKHIR (TEST SET)")
    print("====================================")

    y_test_pred = final_model.predict(X_test)
    
    final_f1_test = f1_score(y_test, y_test_pred, average="macro")

    print(f"F1 MACRO (TEST SET): {final_f1_test:.4f}")
    print("\nClassification Report (Test Set):")
    print(classification_report(y_test, y_test_pred, digits=4))
    
    print("\nConfusion Matrix (Test Set):")
    cm = confusion_matrix(y_test, y_test_pred)
    print(cm)
    
    # ROC-AUC (Jika model mendukung predict_proba)
    if hasattr(final_model, "predict_proba"):
        y_test_proba = final_model.predict_proba(X_test)[:,1]
        try:
            roc_auc = roc_auc_score(y_test, y_test_proba)
            print(f"\nROC-AUC (TEST SET): {roc_auc:.4f}")
            
            # Plot ROC Curve
            fpr, tpr, _ = roc_curve(y_test, y_test_proba)
            plt.figure(figsize=(6, 5)); 
            plt.plot(fpr, tpr, label=f'{final_model_name} (AUC = {roc_auc:.2f})');
            plt.plot([0, 1], [0, 1], 'r--');
            plt.xlabel("False Positive Rate (FPR)"); 
            plt.ylabel("True Positive Rate (TPR)"); 
            plt.title("ROC Curve (Test Set)");
            plt.legend();
            plt.tight_layout(); 
            plt.savefig("roc_test.png", dpi=120)
            plt.show()
        except Exception as e:
            print(f"ROC-AUC Error: {e}")

    # --- LANGKAH 6: SIMPAN MODEL ---
    print("\n====================================")
    print("STEP 6: SIMPAN MODEL")
    print("====================================")
    joblib.dump(final_model, MODEL_OUTPUT)
    print(f"Model tersimpan ke {MODEL_OUTPUT}")

    # --- LANGKAH 7: DEPLOYMENT (PANDUAN FLASK) ---
    print("\n====================================")
    print("STEP 7: DEPLOYMENT (PANDUAN FLASK)")
    print("====================================")
    print("Model siap deploy. Untuk menjalankan Flask Endpoint, Anda perlu: ")
    print("1. Menginstal Flask (pip install flask).")
    print("2. Membuat file baru (misal: 'app.py') dengan kode di bawah.")
    print("3. Menjalankan 'python app.py' di terminal.")