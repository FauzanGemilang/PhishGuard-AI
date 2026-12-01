
import pandas as pd

# Membaca dataset
df = pd.read_csv("dataset/raw/legitphish.csv")

# Menampilkan 5 data pertama
print("\n=== 5 DATA PERTAMA ===")
print(df.head())

# Informasi dataset
print("\n=== INFORMASI DATASET ===")
print(df.info())

# Nama kolom
print("\n=== NAMA KOLOM ===")
print(df.columns.tolist())

# Memeriksa data kosong
print("\n=== DATA KOSONG ===")
print(df.isnull().sum())

# Memeriksa data duplikat
print("\n=== DATA DUPLIKAT ===")
print(df.duplicated().sum())

# Jumlah baris dan kolom
print("\n=== UKURAN DATASET ===")
print(df.shape)
