
import json
import ipaddress
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import tldextract
from sklearn.model_selection import GroupShuffleSplit


# ==========================================
# 1. KONFIGURASI
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "dataset" / "processed" / "processed_dataset.csv"
FEATURE_PATH = ROOT / "ml" / "model" / "feature_columns.json"
OUTPUT_DIR = ROOT / "dataset" / "splits"

TARGET_COLUMN = "ClassLabel"

RANDOM_STATE = 42
N_TRIALS = 500

# Gunakan snapshot Public Suffix List lokal,
# sehingga tidak perlu mengunduh daftar suffix setiap kali.
extractor = tldextract.TLDExtract(
    suffix_list_urls=(),
    include_psl_private_domains=True
)


# ==========================================
# 2. FUNGSI MENGAMBIL DOMAIN
# ==========================================

def extract_domain(url):
    """
    Mengambil domain utama dari URL.
    Contoh:
    shop.example.com -> example.com
    login.example.com -> example.com
    """

    url = str(url).strip()

    if not url:
        raise ValueError("URL kosong ditemukan.")

    # Menangani URL tanpa scheme
    normalized_url = (
        url if "://" in url or url.startswith("//")
        else "//" + url
    )

    parsed = urlsplit(normalized_url)
    hostname = parsed.hostname

    if not hostname:
        raise ValueError(f"Domain tidak valid: {url}")

    hostname = hostname.lower().rstrip(".")

    # Menangani alamat IP
    try:
        ipaddress.ip_address(hostname)
        return hostname
    except ValueError:
        pass

    result = extractor(hostname)

    # Mendukung beberapa versi tldextract
    registered_domain = result.top_domain_under_public_suffix

    return registered_domain or hostname

    # Jika suffix tidak dikenali, gunakan hostname
    return registered_domain or hostname


# ==========================================
# 3. FUNGSI MEMILIH GROUP SPLIT
# ==========================================

def select_group_split(data, test_size, seed):
    """
    Memilih split berdasarkan domain.
    Mencari pembagian yang mendekati ukuran
    dan distribusi label yang diinginkan.
    """

    y = data[TARGET_COLUMN].reset_index(drop=True)
    groups = data["_domain_group"].reset_index(drop=True)

    splitter = GroupShuffleSplit(
        n_splits=N_TRIALS,
        test_size=test_size,
        random_state=seed
    )

    overall_rate = y.mean()

    best_split = None
    best_score = float("inf")

    for train_idx, test_idx in splitter.split(
        data,
        y,
        groups
    ):

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        # Kedua bagian harus memiliki dua kelas
        if y_train.nunique() < 2 or y_test.nunique() < 2:
            continue

        actual_size = len(test_idx) / len(data)

        size_error = abs(actual_size - test_size)

        class_error = abs(
            y_test.mean() - overall_rate
        )

        train_class_error = abs(
            y_train.mean() - overall_rate
        )

        score = (
            2 * size_error
            + 5 * class_error
            + train_class_error
        )

        if score < best_score:
            best_score = score
            best_split = (train_idx, test_idx)

    if best_split is None:
        raise ValueError(
            "Group Split gagal menghasilkan kedua kelas. "
            "Periksa distribusi label dan domain."
        )

    return best_split


# ==========================================
# 4. MEMBACA DATASET DAN FITUR
# ==========================================

print("\n========== MEMBACA DATASET ==========")

df = pd.read_csv(DATA_PATH)

with open(FEATURE_PATH, "r", encoding="utf-8") as file:
    feature_columns = json.load(file)

print("Jumlah data:", len(df))
print("Jumlah fitur:", len(feature_columns))


# ==========================================
# 5. VALIDASI DATA
# ==========================================

required_columns = (
    ["URL"] + feature_columns + [TARGET_COLUMN]
)

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Kolom tidak ditemukan: {missing_columns}"
    )

if df[TARGET_COLUMN].isnull().any():
    raise ValueError("Masih ada label kosong.")

if not set(df[TARGET_COLUMN].unique()).issubset({0, 1}):
    raise ValueError("Label harus bernilai 0 atau 1.")

if df["URL"].isnull().any():
    raise ValueError("Masih ada URL kosong.")


# ==========================================
# 6. MEMBUAT GROUP DOMAIN
# ==========================================

print("\n========== MENGELOMPOKKAN DOMAIN ==========")

df["_domain_group"] = df["URL"].apply(extract_domain)

print("Jumlah domain unik:", df["_domain_group"].nunique())


# ==========================================
# 7. MEMBAGI DATA TRAIN DAN TEST
# ==========================================

print("\n========== MEMBAGI TRAIN DAN TEST ==========")

train_val_idx, test_idx = select_group_split(
    df,
    test_size=0.15,
    seed=RANDOM_STATE
)

train_val_df = df.iloc[train_val_idx].reset_index(drop=True)

# 15% dari keseluruhan data berarti:
# 15 / 85 dari data train + validation
validation_ratio = 0.15 / 0.85

train_relative_idx, validation_relative_idx = (
    select_group_split(
        train_val_df,
        test_size=validation_ratio,
        seed=RANDOM_STATE + 1
    )
)

train_idx = train_val_idx[train_relative_idx]
validation_idx = train_val_idx[validation_relative_idx]


# ==========================================
# 8. MEMBUAT DATASET FINAL
# ==========================================

train_df = df.iloc[train_idx].copy()
validation_df = df.iloc[validation_idx].copy()
test_df = df.iloc[test_idx].copy()

# Urutan kolom yang disimpan
output_columns = [
    "URL",
    "domain_group"
] + feature_columns + [TARGET_COLUMN]

train_df = train_df.rename(
    columns={"_domain_group": "domain_group"}
)[output_columns]

validation_df = validation_df.rename(
    columns={"_domain_group": "domain_group"}
)[output_columns]

test_df = test_df.rename(
    columns={"_domain_group": "domain_group"}
)[output_columns]


# ==========================================
# 9. MEMASTIKAN TIDAK ADA DOMAIN OVERLAP
# ==========================================

train_domains = set(train_df["domain_group"])
validation_domains = set(validation_df["domain_group"])
test_domains = set(test_df["domain_group"])

assert train_domains.isdisjoint(validation_domains)
assert train_domains.isdisjoint(test_domains)
assert validation_domains.isdisjoint(test_domains)

print("\n========== VALIDASI DOMAIN ==========")
print("Train vs Validation:", len(train_domains & validation_domains))
print("Train vs Test:", len(train_domains & test_domains))
print("Validation vs Test:", len(validation_domains & test_domains))


# ==========================================
# 10. MENYIMPAN DATASET
# ==========================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
validation_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)


# ==========================================
# 11. RINGKASAN PEMBAGIAN
# ==========================================

datasets = {
    "training": train_df,
    "validation": validation_df,
    "testing": test_df
}

summary = {}

print("\n========== HASIL GROUP SPLIT ==========")

for name, data in datasets.items():

    label_counts = data[TARGET_COLUMN].value_counts().to_dict()

    phishing_count = int(label_counts.get(0, 0))
    legitimate_count = int(label_counts.get(1, 0))

    print(f"\n{name.upper()}")
    print("Jumlah data:", len(data))
    print("Persentase:", round(len(data) / len(df) * 100, 2), "%")
    print("Phishing:", phishing_count)
    print("Legitimate:", legitimate_count)
    print("Jumlah domain:", data["domain_group"].nunique())

    summary[name] = {
        "total_data": len(data),
        "percentage": round(len(data) / len(df) * 100, 2),
        "phishing": phishing_count,
        "legitimate": legitimate_count,
        "unique_domains": data["domain_group"].nunique()
    }


with open(OUTPUT_DIR / "split_summary.json", "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)

print("\n=========================================")
print("GROUP SPLIT BERHASIL!")
print("File tersimpan di:", OUTPUT_DIR)
print("=========================================")
