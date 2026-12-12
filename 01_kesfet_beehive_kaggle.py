from pathlib import Path
import pandas as pd

# 1. Veri seti yollarını tanımla
dataset_dir = Path(r"C:\beehive-sounds-kaggle")
csv_path = dataset_dir / "all_data_updated.csv"
audio_dir = dataset_dir / "sound_files"

# 2. CSV dosyasını oku
df = pd.read_csv(csv_path)

print("Satır ve sütun sayısı:", df.shape)
print("\nSütun isimleri:")
print(df.columns.tolist())

print("\nİlk 5 satır:")
print(df.head())

# 3. Ses klasöründeki dosya sayısını kontrol et
if audio_dir.exists():
  audio_files = [f for f in audio_dir.rglob("*") if f.is_file()]
  print("\nsound_files içindeki toplam dosya sayısı:", len(audio_files))
  print("Örnek 5 dosya adı:", [f.name for f in audio_files[:5]])
else:
  print("\nsound_files klasörü bulunamadı!")