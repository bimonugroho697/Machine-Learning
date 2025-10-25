```markdown
# 🎓 Proyek Machine Learning: Prediksi Kelulusan Mahasiswa

**Author:** M. Bimo Tri Nugroho

---

## Deskripsi Proyek

Proyek ini bertujuan untuk membangun, membandingkan, dan mengevaluasi model Machine Learning Klasifikasi untuk memprediksi probabilitas **kelulusan tepat waktu** (`Lulus: 1`, `Gagal: 0`) pada dataset tabular mahasiswa.

Proyek ini mengikuti siklus Machine Learning yang sistematis dari **Pertemuan 4 hingga 7**, mencakup:
1.  **Data Preparation** & Feature Engineering.
2.  **Modeling** (Baseline, Ensemble, Deep Learning).
3.  **Validasi** dan **Evaluasi** (F1, AUC, Confusion Matrix).

---

## Struktur Repositori

```

.
├── dataset/
│   ├── kelulusan\_mahasiswa.csv     \# Data mentah
│   └── processed\_kelulusan.csv     \# Data bersih + Feature Engineering
├── source/
│   ├── pertemuan\_4.py              \# Data Preparation & Feature Engineering
│   ├── p5\_modeling.py              \# Modeling (LogReg, RF, SVM) & Seleksi Model
│   ├── p6\_random\_forest.py         \# Fokus Random Forest & Feature Importance
│   └── p7\_ann\_klasifikasi.py       \# Implementasi ANN/Keras
├── model.pkl                       \# Model final terbaik (dari P5/P6)
├── rf\_model.pkl                    \# Model Random Forest terbaik (P6)
├── learning\_curve\_ann.png          \# Grafik hasil training ANN (P7)
└── README.md                       \# File ini

````

---

## 🛠️ Lingkungan dan Instalasi

Proyek ini dikembangkan menggunakan **Python 3.10** dan disarankan menggunakan lingkungan virtual (`.venv`).

### Prasyarat

1.  **Aktivasi Virtual Environment (Git Bash/MINGW64):**
    ```bash
    source .venv/Scripts/activate
    ```

2.  **Instalasi Library:**
    ```bash
    pip install pandas scikit-learn matplotlib seaborn joblib tensorflow
    ```

---

## 🔬 Ringkasan Hasil Eksperimen

Pada dataset kecil ini, semua model mencapai performa prediksi yang sempurna, menunjukkan korelasi yang sangat kuat antara fitur (`IPK`, `Waktu_Belajar_Jam`, `IPK_x_Study`) dan label kelulusan.

| Pertemuan | Model Utama | Metrik Kunci (Test Set) | Justifikasi Model |
| :--- | :--- | :--- | :--- |
| **P5 (Modeling)** | **Logistic Regression (Baseline)** | F1 = 1.0000, AUC = 1.0000 | Dipilih berdasarkan **Prinsip Parsimoni** (Occam's Razor): kinerja sempurna dengan model paling sederhana dan mudah diinterpretasikan. |
| **P6 (Random Forest)** | **Random Forest (Tuned)** | F1 = 1.0000, AUC = 1.0000 | Memberi baseline yang kuat dan menemukan bahwa **IPK** dan **IPK_x_Study** adalah fitur dengan *importance* tertinggi. |
| **P7 (ANN/Keras)** | **MLP Sederhana** | F1 $\approx$ 1.0000, AUC $\approx$ 1.0000 | Mendemonstrasikan implementasi Deep Learning (MLP 2 *hidden layer*, Adam, Early Stopping) yang juga mencapai performa maksimal. |

---

## ▶️ Panduan Menjalankan Script

Jalankan *script* di bawah ini secara berurutan dari direktori utama proyek (`C:\Machine Learning`):

### 1. Data Preparation (P4)
```bash
python source/pertemuan_4.py
````

### 2\. Modeling & Seleksi (P5)

```bash
python source/p5_modeling.py
```

### 3\. Random Forest Mendalam (P6)

```bash
python source/p6_random_forest.py
```

### 4\. Artificial Neural Network (P7)

```bash
python source/p7_ann_klasifikasi.py
```