
import json
import math
from pathlib import Path

import joblib
import pandas as pd

from feature_extraction import extract_features


# ==========================================
# 1. KONFIGURASI PATH
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "ml/model/phishing_model.pkl"

FEATURE_PATH = ROOT / "ml/model/feature_columns.json"


# ==========================================
# 2. MEMUAT MODEL DAN FITUR
# ==========================================

print("\n======================================")
print("       PHISHGUARD AI - PREDICTION")
print("======================================")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model tidak ditemukan: {MODEL_PATH}"
    )

if not FEATURE_PATH.exists():
    raise FileNotFoundError(
        f"Feature columns tidak ditemukan: {FEATURE_PATH}"
    )

model = joblib.load(MODEL_PATH)

with open(
    FEATURE_PATH,
    "r",
    encoding="utf-8"
) as file:

    feature_columns = json.load(file)

print("\nModel berhasil dimuat.")
print("Jumlah fitur:", len(feature_columns))


# ==========================================
# 3. VALIDASI MODEL
# ==========================================

if model.n_features_in_ != len(feature_columns):

    raise ValueError(
        "Jumlah fitur model tidak sesuai dengan feature_columns.json"
    )

if set(model.classes_) != {0, 1}:

    raise ValueError(
        "Kelas model tidak sesuai. "
        "Model harus memiliki label 0 dan 1."
    )

print("Validasi model berhasil.")


# ==========================================
# 4. FUNGSI PREDIKSI URL
# ==========================================

def predict_url(url):

    if not isinstance(url, str) or not url.strip():

        raise ValueError("URL tidak boleh kosong.")

    url = url.strip()

    # --------------------------------------
    # EKSTRAKSI FITUR
    # --------------------------------------

    features = extract_features(url)

    # --------------------------------------
    # VALIDASI FITUR
    # --------------------------------------

    missing = [
        feature
        for feature in feature_columns
        if feature not in features
    ]

    if missing:

        raise ValueError(
            f"Fitur tidak ditemukan: {missing}"
        )

    values = []

    for feature in feature_columns:

        value = features[feature]

        if isinstance(value, bool) or not isinstance(
            value, (int, float)
        ):

            raise ValueError(
                f"Fitur {feature} bukan numerik."
            )

        if not math.isfinite(value):

            raise ValueError(
                f"Fitur {feature} memiliki nilai tidak valid."
            )

        values.append(value)

    # --------------------------------------
    # MEMBUAT DATAFRAME
    # --------------------------------------

    X = pd.DataFrame(
        [values],
        columns=feature_columns
    )

    # --------------------------------------
    # PREDIKSI
    # --------------------------------------

    prediction = int(model.predict(X)[0])

    probabilities = model.predict_proba(X)[0]

    classes = list(model.classes_)

    phishing_probability = float(
        probabilities[classes.index(0)]
    )

    legitimate_probability = float(
        probabilities[classes.index(1)]
    )

    # --------------------------------------
    # HASIL PREDIKSI
    # --------------------------------------

    if prediction == 0:

        result = "PHISHING"

    else:

        result = "LEGITIMATE"

    return {
        "url": url,
        "prediction": prediction,
        "result": result,
        "phishing_probability": phishing_probability,
        "legitimate_probability": legitimate_probability
    }


# ==========================================
# 5. MENAMPILKAN HASIL
# ==========================================

def display_result(result):

    print("\n======================================")
    print("          HASIL DETEKSI URL")
    print("======================================")

    print("\nURL:")
    print(result["url"])

    print("\nStatus klasifikasi:")

    if result["prediction"] == 0:

        print("WARNING: PHISHING")

    else:

        print("AMAN MENURUT MODEL: LEGITIMATE")

    print("\nProbabilitas:")

    print(
        "Phishing   :",
        f"{result['phishing_probability'] * 100:.2f}%"
    )

    print(
        "Legitimate :",
        f"{result['legitimate_probability'] * 100:.2f}%"
    )

    print("\n======================================")


# ==========================================
# 6. PROGRAM UTAMA
# ==========================================

def main():

    print("\nPhishGuard AI siap digunakan.")

    print("\nMasukkan URL untuk diperiksa.")

    print("Ketik 'exit' untuk keluar.")

    while True:

        print("\n--------------------------------------")

        url = input("Masukkan URL: ").strip()

        if url.lower() in ["exit", "quit", "keluar"]:

            print("\nPhishGuard AI dihentikan.")

            break

        try:

            result = predict_url(url)

            display_result(result)

        except Exception as error:

            print("\nGagal melakukan prediksi.")

            print("Penyebab:", error)


# ==========================================
# 7. EKSEKUSI
# ==========================================

if __name__ == "__main__":

    main()
