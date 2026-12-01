
import json
from pathlib import Path

import pandas as pd
from feature_extraction import extract_features


# ======================================
# 1. PATH
# ======================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "dataset/processed/processed_dataset.csv"

OUTPUT_PATH = ROOT / "dataset/processed/processed_dataset_v2.csv"

FEATURE_PATH = ROOT / "ml/model/feature_columns.json"

ERROR_PATH = ROOT / "reports/feature_extraction_errors.csv"


# ======================================
# 2. MEMBACA FITUR MODEL
# ======================================

with open(FEATURE_PATH, "r", encoding="utf-8") as file:
    feature_columns = json.load(file)


# ======================================
# 3. MEMBACA DATASET LAMA
# ======================================

print("\n====================================")
print(" PHISHGUARD AI - REBUILD DATASET")
print("====================================")

df = pd.read_csv(INPUT_PATH)

print("Jumlah data awal:", len(df))


# ======================================
# 4. VALIDASI KOLOM
# ======================================

required = ["URL", "ClassLabel"]

for col in required:

    if col not in df.columns:
        raise ValueError(f"Kolom {col} tidak ditemukan.")

if df[required].isnull().any().any():
    raise ValueError("URL atau label masih kosong.")

df["ClassLabel"] = pd.to_numeric(
    df["ClassLabel"],
    errors="raise"
)

if not df["ClassLabel"].isin([0, 1]).all():
    raise ValueError("Label tidak valid.")


# ======================================
# 5. EKSTRAKSI ULANG SELURUH URL
# ======================================

results = []
errors = []

total = len(df)

print("\nMulai ekstraksi fitur...")

for index, row in df.iterrows():

    url = row["URL"]

    try:

        features = extract_features(url)

        # Memastikan urutan fitur sama
        if list(features.keys()) != feature_columns:

            raise ValueError("Urutan fitur tidak sesuai.")

        # Memastikan seluruh nilai numerik valid
        for value in features.values():

            if not isinstance(value, (int, float)):
                raise ValueError("Fitur bukan numerik.")

            if not pd.notna(value):
                raise ValueError("Fitur tidak valid.")

        record = {
            "URL": url,
            **features,
            "ClassLabel": int(row["ClassLabel"])
        }

        results.append(record)

    except Exception as error:

        errors.append({
            "URL": url,
            "Error": str(error)
        })

    # Menampilkan progres setiap 10.000 data
    if (index + 1) % 10000 == 0:

        print(
            f"Progress: {index + 1}/{total}"
        )


# ======================================
# 6. MEMBUAT DATAFRAME BARU
# ======================================

new_df = pd.DataFrame(results)

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

ERROR_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)


# ======================================
# 7. MENYIMPAN DATASET BARU
# ======================================

new_df.to_csv(
    OUTPUT_PATH,
    index=False
)

if errors:

    pd.DataFrame(errors).to_csv(
        ERROR_PATH,
        index=False
    )


# ======================================
# 8. HASIL AKHIR
# ======================================

print("\n====================================")
print("       HASIL REBUILD DATASET")
print("====================================")

print("Data awal:", total)
print("Berhasil:", len(new_df))
print("Gagal:", len(errors))

print("\nDistribusi label:")

print(
    new_df["ClassLabel"].value_counts()
)

print("\nJumlah fitur:", len(feature_columns))

print("\nJumlah data kosong:")
print(new_df.isnull().sum().sum())

print("\nDataset baru tersimpan:")
print(OUTPUT_PATH)

if errors:

    print("\nFile kesalahan:")
    print(ERROR_PATH)

print("\nREBUILD DATASET SELESAI!")
