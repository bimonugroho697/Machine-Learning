import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import os # Untuk memastikan file output disimpan

# --- 0. KONFIGURASI DAN PREPARASI ---
FILE_INPUT = "dataset/kelulusan_mahasiswa.csv"
FILE_OUTPUT = "dataset/processed_kelulusan.csv"
TEST_SIZE_TEMP = 0.3 # 30% untuk Validation + Test
TEST_SIZE_FINAL = 0.5 # Setengah dari 30% = 15% untuk Test
RANDOM_STATE = 42 # Untuk reproduksibilitas

# Pastikan file CSV tersedia di direktori yang sama
if not os.path.exists(FILE_INPUT):
    print(f"ERROR: File {FILE_INPUT} tidak ditemukan.")
    print("Pastikan Anda sudah membuat file CSV dengan 40 baris data.")
else:
    # --- 1. COLLECTION (PENGUMPULAN DATA) ---
    print("====================================")
    print("STEP 1: COLLECTION & LOAD DATA")
    print("====================================")
    
    df = pd.read_csv(FILE_INPUT)
    print(df.info())
    print("\n--- 5 Baris Pertama Data ---")
    print(df.head())

    # --- 2. CLEANING (PEMBERSIHAN DATA) ---
    print("\n====================================")
    print("STEP 2: CLEANING DATA")
    print("====================================")

    # A. Missing Value Check
    print("\n--- Pemeriksaan Missing Value ---")
    print(df.isnull().sum())
    # Karena tidak ada missing value, tidak perlu imputasi.

    # B. Hapus Duplikasi
    jumlah_duplikat = df.duplicated().sum()
    df = df.drop_duplicates()
    print(f"\nJumlah baris duplikat yang dihapus: {jumlah_duplikat}")
    print(f"Jumlah baris setelah cleaning: {len(df)}")

    # C. Outlier (Visualisasi Boxplot)
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    sns.boxplot(x=df['IPK'])
    plt.title('Boxplot IPK')
    
    plt.subplot(1, 3, 2)
    sns.boxplot(x=df['Jumlah_Absensi'])
    plt.title('Boxplot Absensi')
    
    plt.subplot(1, 3, 3)
    sns.boxplot(x=df['Waktu_Belajar_Jam'])
    plt.title('Boxplot Waktu Belajar')
    plt.tight_layout()
    plt.show()

    # --- 3. EXPLORATORY DATA ANALYSIS (EDA) ---
    print("\n====================================")
    print("STEP 3: EDA (ANALISIS DATA)")
    print("====================================")

    # A. Statistik Deskriptif
    print("\n--- Statistik Deskriptif ---")
    print(df.describe())

    # B. Histogram Distribusi IPK
    plt.figure(figsize=(7, 5))
    sns.histplot(df['IPK'], bins=10, kde=True)
    plt.title('Distribusi Nilai IPK')
    plt.show()

    # C. Scatterplot (IPK vs Waktu Belajar)
    plt.figure(figsize=(7, 5))
    sns.scatterplot(x='IPK', y='Waktu_Belajar_Jam', data=df, hue='Lulus', palette='coolwarm', style='Lulus', s=100)
    plt.title('IPK vs Waktu Belajar (Berdasarkan Kelulusan)')
    plt.xlabel('IPK')
    plt.ylabel('Waktu Belajar (Jam)')
    plt.legend(title='Lulus (1=Ya, 0=Tidak)')
    plt.show()

    # D. Heatmap Korelasi
    plt.figure(figsize=(8, 6))
    correlation_matrix = df.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title('Heatmap Korelasi Antar Fitur')
    plt.show()

    # --- 4. FEATURE ENGINEERING ---
    print("\n====================================")
    print("STEP 4: FEATURE ENGINEERING")
    print("====================================")
    
    # Fitur Turunan 1: Rasio Absensi (Asumsi total pertemuan 14)
    df['Rasio_Absensi'] = df['Jumlah_Absensi'] / 14
    
    # Fitur Turunan 2: Interaksi IPK x Waktu Belajar
    df['IPK_x_Study'] = df['IPK'] * df['Waktu_Belajar_Jam']

    print("\n--- Dataset Setelah Feature Engineering ---")
    print(df.head())
    
    # Simpan data yang sudah diproses
    df.to_csv(FILE_OUTPUT, index=False)
    print(f"\nFile '{FILE_OUTPUT}' (data bersih + fitur baru) telah disimpan.")


    # --- 5. SPLITTING DATASET (STRATIFIED) ---
    print("\n====================================")
    print("STEP 5: SPLITTING DATASET")
    print("====================================")

    X = df.drop('Lulus', axis=1) # Fitur
    y = df['Lulus']              # Label

    # 1. Split Train (70%) dan Temp (30%)
    # stratify=y penting untuk klasifikasi
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=TEST_SIZE_TEMP, stratify=y, random_state=RANDOM_STATE)

    # 2. Split Temp (30%) menjadi Validation (15%) dan Test (15%)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=TEST_SIZE_FINAL, stratify=y_temp, random_state=RANDOM_STATE)

    print(f"\nStrategi: Train ({1-TEST_SIZE_TEMP:.0%}) / Validation ({TEST_SIZE_TEMP*TEST_SIZE_FINAL:.0%}) / Test ({TEST_SIZE_TEMP*TEST_SIZE_FINAL:.0%})")
    
    print("--- Ukuran Dataset Hasil Splitting ---")
    print(f"X_train: {X_train.shape}, y_train: {y_train.shape} ({len(X_train)} baris)")
    print(f"X_val: {X_val.shape}, y_val: {y_val.shape} ({len(X_val)} baris)")
    print(f"X_test: {X_test.shape}, y_test: {y_test.shape} ({len(X_test)} baris)")
    
    # Cek proporsi Lulus di setiap set (untuk validasi stratified split)
    print("\nProporsi Lulus (1) di setiap set:")
    print(f"Train: {y_train.mean():.2f}")
    print(f"Validation: {y_val.mean():.2f}")
    print(f"Test: {y_test.mean():.2f}")