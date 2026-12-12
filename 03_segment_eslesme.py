from pathlib import Path
import pandas as pd

dataset_dir = Path(r"C:\beehive-sounds-kaggle")
csv_path = dataset_dir / "all_data_updated.csv"
audio_dir = dataset_dir / "sound_files"

df = pd.read_csv(csv_path)

# CSV'deki '2022-06-08--14-52-28_1.raw' -> '2022-06-08--14-52-28_1'
df["base_name"] = df["file name"].astype(str).str.replace(".raw", "", regex=False)

wav_files = [p for p in audio_dir.rglob("*.wav") if p.is_file()]
print("Toplam .wav dosyası:", len(wav_files))

# Her .wav dosyasının '__segment' öncesindeki kök adını bulalım
# Örn: '2022-06-05--17-41-01_2__segment0.wav' -> '2022-06-05--17-41-01_2'
wav_bases = [p.stem.split("__segment")[0] for p in wav_files]
wav_base_counts = pd.Series(wav_bases).value_counts()

csv_base_set = set(df["base_name"])
matched_wavs = sum(1 for b in wav_bases if b in csv_base_set)
matched_csv_rows = df["base_name"].isin(set(wav_bases)).sum()

print("CSV'de karşılığı bulunan .wav segment sayısı:", matched_wavs)
print("En az bir .wav segmenti bulunan CSV satır sayısı:", matched_csv_rows, "/", len(df))
print("\nÖrnek segment sayıları (kayıt başına kaç segment):")
print(wav_base_counts.head(10))