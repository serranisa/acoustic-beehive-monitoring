from pathlib import Path
import pandas as pd

dataset_dir = Path(r"C:\beehive-sounds-kaggle")
csv_path = dataset_dir / "all_data_updated.csv"
audio_dir = dataset_dir / "sound_files"

df = pd.read_csv(csv_path)

# 1. İlgili etiket sütunlarının dağılımı
for col in ["queen presence", "queen acceptance", "queen status", "target"]:
  if col in df.columns:
    print(f"\n--- {col} dağılımı ---")
    print(df[col].value_counts(dropna=False))

# 2. CSV'deki benzersiz file name sayısı ve ilk 5 örnek
if "file name" in df.columns:
  print("\nCSV toplam satır:", len(df))
  print("CSV benzersiz file name sayısı:", df["file name"].nunique())
  print("Örnek file name değerleri:", df["file name"].head().tolist())

# 3. Klasördeki gerçek .wav dosya adlarıyla karşılaştırma
wav_files = {p.name for p in audio_dir.rglob("*.wav") if p.is_file()}
print("Klasördeki toplam .wav sayısı:", len(wav_files))

if "file name" in df.columns:
  csv_names = set(df["file name"].dropna().astype(str))
  matched = csv_names.intersection(wav_files)
  print("Birebir isim eşleşen dosya sayısı:", len(matched))