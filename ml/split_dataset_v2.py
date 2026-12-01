
import pandas as pd
import tldextract

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit


# =========================================
# 1. PATH
# =========================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    ROOT / "dataset/processed/processed_dataset_v2.csv"
)

OUTPUT_DIR = ROOT / "dataset/splits"


# =========================================
# 2. KONFIGURASI
# =========================================

RANDOM_STATE = 42

TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15

# Offline: tidak mengunduh Public Suffix List
extractor = tldextract.TLDExtract(
    suffix_list_urls=()
)


# =========================================
# 3. FUNGSI EKSTRAKSI DOMAIN
# =========================================

def get_domain(url):

    url = str(url).strip()

    if not url:
        raise ValueError("URL kosong")

    # Mendukung URL tanpa scheme
    if "://" not in url:
        url = "http://" + url

    result = extractor(url)

    domain = result.top_domain_under_public_suffix

    # Fallback untuk IP atau hostname lokal
    if not domain:
        domain = result.domain or result.subdomain

    if not domain:
        raise ValueError(f"Domain tidak valid: {url}")

    return domain.lower()


# =========================================
# 4. MEMBACA DATASET
# =========================================

print("\n====================================")
print(" PHISHGUARD AI - GROUP SPLIT V2")
print("====================================")

df = pd.read_csv(INPUT_PATH)

print("Total data:", len(df))

if not {"URL", "ClassLabel"}.issubset(df.columns):
    raise ValueError("Kolom URL atau ClassLabel tidak ditemukan.")

if df[["URL", "ClassLabel"]].isnull().any().any():
    raise ValueError("Ada URL atau label kosong.")

if not df["ClassLabel"].isin([0, 1]).all():
    raise ValueError("Label harus 0 atau 1.")


# =========================================
# 5. MEMBUAT GROUP DOMAIN
# =========================================

print("\nMengekstrak domain...")

df["_domain"] = df["URL"].apply(get_domain)

print("Jumlah domain unik:", df["_domain"].nunique())


# =========================================
# 6. SPLIT TRAIN DAN TEST
# =========================================

print("\nMembagi train dan test...")

split_1 = GroupShuffleSplit(
    n_splits=1,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

train_idx, test_idx = next(
    split_1.split(
        df,
        groups=df["_domain"]
    )
)

train_val = df.iloc[train_idx].copy()
test = df.iloc[test_idx].copy()


# =========================================
# 7. SPLIT TRAIN DAN VALIDATION
# =========================================

print("Membagi train dan validation...")

val_fraction = (
    VALIDATION_SIZE / (1 - TEST_SIZE)
)

split_2 = GroupShuffleSplit(
    n_splits=1,
    test_size=val_fraction,
    random_state=RANDOM_STATE
)

train_idx_2, val_idx = next(
    split_2.split(
        train_val,
        groups=train_val["_domain"]
    )
)

train = train_val.iloc[train_idx_2].copy()
validation = train_val.iloc[val_idx].copy()


# =========================================
# 8. VALIDASI GROUP LEAKAGE
# =========================================

train_groups = set(train["_domain"])
val_groups = set(validation["_domain"])
test_groups = set(test["_domain"])

assert train_groups.isdisjoint(val_groups)
assert train_groups.isdisjoint(test_groups)
assert val_groups.isdisjoint(test_groups)

print("\nGroup leakage: TIDAK DITEMUKAN")


# =========================================
# 9. SIMPAN DATASET
# =========================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# Kolom internal domain tidak ikut disimpan
columns = [
    col for col in df.columns
    if col != "_domain"
]

train[columns].to_csv(
    OUTPUT_DIR / "train_v2.csv",
    index=False
)

validation[columns].to_csv(
    OUTPUT_DIR / "validation_v2.csv",
    index=False
)

test[columns].to_csv(
    OUTPUT_DIR / "test_v2.csv",
    index=False
)


# =========================================
# 10. LAPORAN HASIL
# =========================================

print("\n====================================")
print("       HASIL GROUP SPLIT")
print("====================================")

for name, data in [
    ("TRAIN", train),
    ("VALIDATION", validation),
    ("TEST", test)
]:

    print(f"\n{name}")

    print("Jumlah data:", len(data))
    print("Jumlah domain:", data["_domain"].nunique())

    print("Distribusi label:")
    print(data["ClassLabel"].value_counts().sort_index())


print("\n====================================")
print("GROUP SPLIT BERHASIL!")
print("====================================")

print("Train      :", OUTPUT_DIR / "train_v2.csv")
print("Validation :", OUTPUT_DIR / "validation_v2.csv")
print("Test       :", OUTPUT_DIR / "test_v2.csv")
