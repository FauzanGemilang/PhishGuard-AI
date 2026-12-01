
import os
import json
import pandas as pd

# ==========================================
# 1. KONFIGURASI
# ==========================================

RAW_PATH = "dataset/raw/legitphish.csv"
OUTPUT_PATH = "dataset/processed/processed_dataset.csv"
FEATURE_PATH = "ml/model/feature_columns.json"

FEATURE_COLUMNS = [
    "url_length",
    "has_ip_address",
    "dot_count",
    "https_flag",
    "url_entropy",
    "token_count",
    "subdomain_count",
    "query_param_count",
    "tld_length",
    "path_length",
    "has_hyphen_in_domain",
    "number_of_digits",
    "tld_popularity",
    "suspicious_file_extension",
    "domain_name_length",
    "percentage_numeric_chars"
]

TARGET_COLUMN = "ClassLabel"

# ==========================================
# 2. MEMBACA DATASET
# ==========================================

print("Membaca dataset...")

df = pd.read_csv(RAW_PATH)

print("Jumlah data awal:", len(df))

# ==========================================
# 3. MEMERIKSA KOLOM
# ==========================================

required_columns = (
    ["URL"] + FEATURE_COLUMNS + [TARGET_COLUMN]
)

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Kolom tidak ditemukan: {missing_columns}"
    )

# ==========================================
# 4. MEMERIKSA LABEL
# ==========================================

print("\nDistribusi label sebelum preprocessing:")
print(df[TARGET_COLUMN].value_counts(dropna=False))

# Hapus baris yang tidak memiliki label
df = df.dropna(subset=[TARGET_COLUMN]).copy()

# Pastikan label hanya 0 dan 1
df = df[df[TARGET_COLUMN].isin([0, 1])].copy()

# ==========================================
# 5. MEMERIKSA DUPLIKAT URL
# ==========================================

# Periksa apakah URL yang sama memiliki label berbeda
label_per_url = df.groupby("URL")[TARGET_COLUMN].nunique()

conflicting_urls = label_per_url[label_per_url > 1]

if len(conflicting_urls) > 0:
    raise ValueError(
        "Ditemukan URL dengan label berbeda. "
        "Perlu diperiksa sebelum duplikat dihapus."
    )

duplicate_count = df.duplicated(subset=["URL"]).sum()

print("\nDuplikat URL yang akan dihapus:", duplicate_count)

# Hapus URL duplikat
df = df.drop_duplicates(
    subset=["URL"],
    keep="first"
).copy()

# ==========================================
# 6. MEMERIKSA FITUR NUMERIK
# ==========================================

for col in FEATURE_COLUMNS:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

# Hapus baris yang memiliki fitur kosong
df = df.dropna(
    subset=FEATURE_COLUMNS + [TARGET_COLUMN]
).copy()

# ==========================================
# 7. MEMASTIKAN LABEL
# ==========================================

df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

# ==========================================
# 8. MEMILIH FITUR DAN TARGET
# ==========================================

processed_df = df[
    ["URL"] + FEATURE_COLUMNS + [TARGET_COLUMN]
].copy()

# ==========================================
# 9. MEMBUAT FOLDER OUTPUT
# ==========================================

os.makedirs("dataset/processed", exist_ok=True)
os.makedirs("ml/model", exist_ok=True)

# ==========================================
# 10. MENYIMPAN DATASET
# ==========================================

processed_df.to_csv(
    OUTPUT_PATH,
    index=False
)

# Simpan urutan fitur untuk digunakan saat prediksi
with open(FEATURE_PATH, "w", encoding="utf-8") as file:
    json.dump(FEATURE_COLUMNS, file, indent=4)

# ==========================================
# 11. MENAMPILKAN HASIL
# ==========================================

print("\n========== HASIL PREPROCESSING ==========")

print("Jumlah data akhir:", len(processed_df))
print("Jumlah fitur:", len(FEATURE_COLUMNS))

print("\nDistribusi label:")
print(processed_df[TARGET_COLUMN].value_counts())

print("\nData kosong:")
print(processed_df.isnull().sum().sum())

print("\nData duplikat URL:")
print(processed_df["URL"].duplicated().sum())

print("\nDataset berhasil disimpan:")
print(OUTPUT_PATH)

print("\nUrutan fitur berhasil disimpan:")
print(FEATURE_PATH)

print("\nPREPROCESSING SELESAI!")
