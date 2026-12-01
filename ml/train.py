
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)



# ==========================================
# 1. KONFIGURASI PATH
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "dataset/splits/train_v2.csv"
VALIDATION_PATH = ROOT / "dataset/splits/validation_v2.csv"
TEST_PATH = ROOT / "dataset/splits/test_v2.csv"

FEATURE_PATH = ROOT / "ml/model/feature_columns.json"
MODEL_PATH = ROOT / "ml/model/phishing_model.pkl"

RESULT_PATH = ROOT / "reports/evaluation"
IMPORTANCE_PATH = RESULT_PATH / "feature_importance.csv"
METRICS_PATH = RESULT_PATH / "validation_metrics_v2.json"

# ==========================================
# 2. MEMBACA DAFTAR FITUR
# ==========================================

print("\n======================================")
print("       PHISHGUARD AI TRAINING")
print("======================================")

with open(FEATURE_PATH, "r", encoding="utf-8") as file:
    feature_columns = json.load(file)

print("\nJumlah fitur:", len(feature_columns))


# ==========================================
# 3. MEMBACA DATASET
# ==========================================

print("\nMembaca dataset...")

train_df = pd.read_csv(TRAIN_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)

print("Jumlah training:", len(train_df))
print("Jumlah validation:", len(validation_df))


# ==========================================
# 4. MEMERIKSA DATA
# ==========================================

required_columns = feature_columns + ["ClassLabel"]

for name, data in [
    ("Training", train_df),
    ("Validation", validation_df)
]:

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Kolom hilang pada {name}: {missing}"
        )

    if data[required_columns].isnull().any().any():
        raise ValueError(
            f"Data kosong ditemukan pada {name}"
        )

    if not data["ClassLabel"].isin([0, 1]).all():
        raise ValueError(
            f"Label tidak valid pada {name}"
        )


for name, data in [
    ("Training", train_df),
    ("Validation", validation_df)
]:
    if not data[feature_columns].apply(
        pd.api.types.is_numeric_dtype
    ).all():
        raise ValueError(
            f"Fitur non-numerik ditemukan pada {name}"
        )

    if not np.isfinite(
        data[feature_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"Nilai inf atau -inf ditemukan pada {name}"
        )

# ==========================================
# 5. MEMISAHKAN FITUR DAN TARGET
# ==========================================

X_train = train_df[feature_columns]
y_train = train_df["ClassLabel"].astype(int)

X_validation = validation_df[feature_columns]
y_validation = validation_df["ClassLabel"].astype(int)

print("\nJumlah fitur training:", X_train.shape[1])


# ==========================================
# 6. MEMBUAT RANDOM FOREST
# ==========================================

print("\nMembuat model Random Forest...")

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=2,
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)


# ==========================================
# 7. TRAINING MODEL
# ==========================================

print("\n======================================")
print("         MEMULAI TRAINING")
print("======================================")

start_time = time.time()

model.fit(X_train, y_train)

training_time = time.time() - start_time

print("\nTraining berhasil!")
print("Waktu training:", round(training_time, 2), "detik")


# ==========================================
# 8. PREDIKSI VALIDATION
# ==========================================

print("\nMelakukan prediksi validation...")

y_pred = model.predict(X_validation)


# ==========================================
# 9. MENGHITUNG METRIK
# ==========================================

# Label 0 = Phishing
# Label 1 = Legitimate

accuracy = accuracy_score(y_validation, y_pred)

precision = precision_score(
    y_validation,
    y_pred,
    pos_label=0,
    zero_division=0
)

recall = recall_score(
    y_validation,
    y_pred,
    pos_label=0,
    zero_division=0
)

f1 = f1_score(
    y_validation,
    y_pred,
    pos_label=0,
    zero_division=0
)


# ==========================================
# 10. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_validation,
    y_pred,
    labels=[0, 1]
)

# Baris = aktual, kolom = prediksi
# Urutan label: 0 phishing, 1 legitimate

tp_phishing = int(cm[0, 0])
fn_phishing = int(cm[0, 1])
fp_phishing = int(cm[1, 0])
tn_legitimate = int(cm[1, 1])


# ==========================================
# 11. MENAMPILKAN HASIL
# ==========================================

print("\n======================================")
print("       HASIL EVALUASI VALIDATION")
print("======================================")

print("Accuracy :", round(accuracy * 100, 2), "%")
print("Precision:", round(precision * 100, 2), "%")
print("Recall   :", round(recall * 100, 2), "%")
print("F1-Score :", round(f1 * 100, 2), "%")

print("\nConfusion Matrix:")
print(cm)

print("\nDetail klasifikasi phishing:")
print("True Positive :", tp_phishing)
print("False Negative:", fn_phishing)
print("False Positive:", fp_phishing)
print("True Negative :", tn_legitimate)

print("\nClassification Report:")

print(
    classification_report(
        y_validation,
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
# 12. FEATURE IMPORTANCE
# ==========================================

importance_df = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n======================================")
print("          FEATURE IMPORTANCE")
print("======================================")

print(importance_df.to_string(index=False))


# ==========================================
# 13. MENYIMPAN MODEL
# ==========================================

MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

RESULT_PATH.mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(model, MODEL_PATH)

importance_df.to_csv(
    IMPORTANCE_PATH,
    index=False
)


# ==========================================
# 14. MENYIMPAN METRIK
# ==========================================

metrics = {
    "model": "Random Forest",
    "training_samples": len(train_df),
    "validation_samples": len(validation_df),
    "features": len(feature_columns),
    "training_time_seconds": round(training_time, 2),

    "accuracy": float(accuracy),
    "precision_phishing": float(precision),
    "recall_phishing": float(recall),
    "f1_phishing": float(f1),

    "true_positive_phishing": tp_phishing,
    "false_negative_phishing": fn_phishing,
    "false_positive_phishing": fp_phishing,
    "true_negative_legitimate": tn_legitimate,

    "confusion_matrix": cm.tolist(),

    "random_forest_parameters": model.get_params()
}

with open(
    METRICS_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metrics,
        file,
        indent=4,
        default=str
    )


# ==========================================
# 15. SELESAI
# ==========================================

print("\n======================================")
print("       TRAINING SELESAI!")
print("======================================")

print("\nModel berhasil disimpan:")
print(MODEL_PATH)

print("\nFeature importance disimpan:")
print(IMPORTANCE_PATH)

print("\nValidation metrics disimpan:")
print(METRICS_PATH)

print("\nPhishGuard AI model siap untuk tahap berikutnya.")
