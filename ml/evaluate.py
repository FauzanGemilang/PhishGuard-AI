
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)


# ==========================================
# 1. KONFIGURASI
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

TEST_PATH = ROOT / "dataset/splits/test_v2.csv"

MODEL_PATH = ROOT / "ml/model/phishing_model.pkl"
FEATURE_PATH = ROOT / "ml/model/feature_columns.json"

OUTPUT_DIR = ROOT / "reports/final_evaluation"


# ==========================================
# 2. MEMBACA MODEL DAN FITUR
# ==========================================

print("\n====================================")
print(" PHISHGUARD AI - FINAL EVALUATION")
print("====================================")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model tidak ditemukan: {MODEL_PATH}")

if not FEATURE_PATH.exists():
    raise FileNotFoundError(f"Feature file tidak ditemukan: {FEATURE_PATH}")

if not TEST_PATH.exists():
    raise FileNotFoundError(f"Dataset testing tidak ditemukan: {TEST_PATH}")

model = joblib.load(MODEL_PATH)

with open(FEATURE_PATH, "r", encoding="utf-8") as file:
    feature_columns = json.load(file)

print("\nModel berhasil dimuat.")
print("Jumlah fitur:", len(feature_columns))


# ==========================================
# 3. MEMBACA DATASET TESTING
# ==========================================

print("\nMembaca dataset testing...")

test_df = pd.read_csv(TEST_PATH)

print("Jumlah data testing:", len(test_df))

if test_df.empty:
    raise ValueError("Dataset testing kosong.")


# ==========================================
# 4. VALIDASI DATASET
# ==========================================

required_columns = feature_columns + ["ClassLabel", "URL"]

missing = [
    col for col in required_columns
    if col not in test_df.columns
]

if missing:
    raise ValueError(
        f"Kolom tidak ditemukan dalam testing: {missing}"
    )

if test_df[["ClassLabel", "URL"]].isnull().any().any():
    raise ValueError("Terdapat data kosong pada URL atau ClassLabel.")

if not test_df["ClassLabel"].isin([0, 1]).all():
    raise ValueError("Label testing tidak valid.")

# Memeriksa nilai numerik pada seluruh fitur
X_test = test_df[feature_columns].apply(
    pd.to_numeric,
    errors="coerce"
)

if X_test.isnull().any().any():
    raise ValueError(
        "Terdapat nilai non-numerik atau NaN pada fitur testing."
    )

if not np.isfinite(X_test.to_numpy(dtype=float)).all():
    raise ValueError(
        "Terdapat nilai infinity pada fitur testing."
    )

# Memastikan urutan kelas model sesuai
if list(model.classes_) != [0, 1]:
    raise ValueError(
        f"Urutan kelas model tidak sesuai: {model.classes_}"
    )

# Memastikan fitur model sesuai dengan dataset
if hasattr(model, "feature_names_in_"):
    if list(model.feature_names_in_) != feature_columns:
        raise ValueError(
            "Urutan fitur model berbeda dengan feature_columns.json."
        )

print("\nValidasi dataset berhasil.")
print("Seluruh fitur numerik dan valid.")
print("Jumlah fitur testing:", X_test.shape[1])


# ==========================================
# 5. MEMISAHKAN TARGET
# ==========================================

# Label 0 = Phishing
# Label 1 = Legitimate

y_test = test_df["ClassLabel"].astype(int)


# ==========================================
# 6. PREDIKSI MODEL
# ==========================================

print("\nMelakukan prediksi testing...")

y_pred = model.predict(X_test)

y_proba = model.predict_proba(X_test)

# Probabilitas phishing (kelas 0)
phishing_probability = y_proba[:, 0]


# ==========================================
# 7. MENGHITUNG METRIK
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    pos_label=0,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    pos_label=0,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    pos_label=0,
    zero_division=0
)

auc = roc_auc_score(
    (y_test == 0).astype(int),
    phishing_probability
)


# ==========================================
# 8. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

# Baris = aktual
# Kolom = prediksi

tp = int(cm[0, 0])
fn = int(cm[0, 1])
fp = int(cm[1, 0])
tn = int(cm[1, 1])


# ==========================================
# 9. MENAMPILKAN HASIL
# ==========================================

print("\n====================================")
print("       HASIL FINAL TESTING")
print("====================================")

print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1-Score  : {f1 * 100:.2f}%")
print(f"ROC-AUC   : {auc:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nDetail hasil klasifikasi:")
print("True Positive :", tp)
print("False Negative:", fn)
print("False Positive:", fp)
print("True Negative :", tn)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=[
            "Phishing",
            "Legitimate"
        ],
        zero_division=0
    )
)


# ==========================================
# 10. MENYIMPAN METRIK
# ==========================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

metrics = {
    "model": "Random Forest",
    "dataset": "LegitPhish_v2",
    "testing_samples": len(test_df),
    "feature_count": len(feature_columns),

    "accuracy": float(accuracy),
    "precision_phishing": float(precision),
    "recall_phishing": float(recall),
    "f1_phishing": float(f1),
    "roc_auc": float(auc),

    "true_positive_phishing": tp,
    "false_negative_phishing": fn,
    "false_positive_phishing": fp,
    "true_negative_legitimate": tn,

    "confusion_matrix": cm.tolist()
}

with open(
    OUTPUT_DIR / "test_metrics_v2.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metrics,
        file,
        indent=4
    )


# ==========================================
# 11. MEMBUAT CONFUSION MATRIX
# ==========================================

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Phishing", "Legitimate"],
    yticklabels=["Phishing", "Legitimate"]
)

plt.title("PhishGuard AI - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix_v2.png",
    dpi=300
)

plt.close()


# ==========================================
# 12. MENYIMPAN HASIL PREDIKSI
# ==========================================

prediction_df = pd.DataFrame({
    "URL": test_df["URL"],
    "Actual": y_test,
    "Predicted": y_pred,
    "Phishing_Probability": phishing_probability
})

prediction_df.to_csv(
    OUTPUT_DIR / "test_predictions_v2.csv",
    index=False
)


# ==========================================
# 13. SELESAI
# ==========================================

print("\n====================================")
print(" FINAL EVALUATION SELESAI!")
print("====================================")

print("\nHasil tersimpan di:", OUTPUT_DIR)

print("\nFile yang dibuat:")
print("- test_metrics_v2.json")
print("- confusion_matrix_v2.png")
print("- test_predictions_v2.csv")

print("\nPhishGuard AI siap untuk tahap berikutnya.")
