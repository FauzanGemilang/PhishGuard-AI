
import json
import math
from pathlib import Path

from feature_extraction import extract_features


# Membaca daftar fitur model
BASE_DIR = Path(__file__).resolve().parent

with open(
    BASE_DIR / "model" / "feature_columns.json",
    "r",
    encoding="utf-8"
) as file:

    expected_features = json.load(file)


# URL contoh untuk pengujian ekstraksi
test_urls = [
    "https://example.com/login",

    "http://192.0.2.10/account?user=123",

    "https://login.example.co.id/account/verify"
]


print("\n====================================")
print(" PHISHGUARD AI - FEATURE EXTRACTION")
print("====================================")


for url in test_urls:

    print("\nURL:", url)

    try:

        features = extract_features(url)

        # Memastikan semua fitur tersedia
        missing = [
            name for name in expected_features
            if name not in features
        ]

        extra = [
            name for name in features
            if name not in expected_features
        ]

        if missing or extra:

            raise ValueError(
                f"Fitur tidak sesuai. "
                f"Missing: {missing}, Extra: {extra}"
            )

        # Memastikan semua nilai numerik dan finite
        for name, value in features.items():

            if not isinstance(value, (int, float)):
                raise ValueError(
                    f"Fitur {name} bukan angka."
                )

            if not math.isfinite(float(value)):
                raise ValueError(
                    f"Fitur {name} tidak valid."
                )

        print("\nHasil ekstraksi:")

        for name, value in features.items():

            print(f"{name}: {value}")

        print("\nJumlah fitur:", len(features))
        print("STATUS: BERHASIL")

    except Exception as error:

        print("STATUS: GAGAL")
        print("Error:", error)


print("\n====================================")
print("PENGUJIAN SELESAI")
print("====================================")
