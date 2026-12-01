
import pandas as pd

# Membaca dataset
df = pd.read_csv("dataset/raw/legitphish.csv")

print("\n========== 1. DISTRIBUSI LABEL ==========")
print(df["ClassLabel"].value_counts(dropna=False))

print("\n========== 2. PROPORSI LABEL ==========")
print(df["ClassLabel"].value_counts(normalize=True, dropna=False) * 100)

print("\n========== 3. DATA DENGAN LABEL KOSONG ==========")
print(df[df["ClassLabel"].isnull()])

print("\n========== 4. CONTOH DATA DUPLIKAT ==========")
print(df[df.duplicated(keep=False)].head(10))

print("\n========== 5. DUPLIKAT BERDASARKAN URL ==========")
print(df["URL"].duplicated().sum())

print("\n========== 6. JUMLAH LABEL UNIK ==========")
print(df["ClassLabel"].unique())

print("\n========== 7. TIPE DATA LABEL ==========")
print(df["ClassLabel"].dtype)
