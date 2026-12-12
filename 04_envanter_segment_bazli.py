#!/usr/bin/env python3
"""
ADIM 1 (v2) - Segment bazlı veri envanteri
01_kesfet / 02_etiket_ve_eslesme / 03_segment_eslesme betiklerinin bulgularını tek yerde birleştirir:
  * CSV'deki her satır = bir ham kayıt (ör. 2022-06-08--14-52-28_1.raw)
  * sound_files içindeki her .wav = o kaydın bir segmenti (ör. ..._1__segment0.wav)
Çıktı: kayıt düzeyi ve segment düzeyi tablolar + kovan x etiket sayıları + tutarlılık kontrolleri.

Kullanım (varsayılan yollar senin kurulumuna göre):
    pip install pandas numpy        (soundfile isteğe bağlı; yoksa yerleşik wave modülü kullanılır)
    python 04_envanter_segment_bazli.py
    python 04_envanter_segment_bazli.py --root "C:\\beehive-sounds-kaggle" --hash   # birebir aynı dosya kontrolü de yapılsın
Etiket kuralı: ana arısız = 1 (pozitif sınıf), ana arılı = 0.
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows konsolunda Türkçe karakter
except Exception:
    pass

SEG_RE = re.compile(r"^(?P<base>.+?)__segment(?P<seg>\d+)$", re.I)
TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})--(\d{2})-(\d{2})-(\d{2})")
PRESENT = {"1", "1.0", "true", "yes", "present", "queenright"}
ABSENT = {"0", "0.0", "false", "no", "absent", "queenless", "noqueen"}
EXTRA_LABEL_COLS = ["queen acceptance", "queen status", "target"]


def pick_col(df, patterns, explicit=None, what=""):
    if explicit:
        if explicit not in df.columns:
            sys.exit(f"'{explicit}' kolonu yok. Mevcut: {list(df.columns)}")
        return explicit
    for pat in patterns:
        for c in df.columns:
            if re.search(pat, str(c), re.I):
                return c
    print(f"[UYARI] {what} kolonu bulunamadı; --*-col ile belirtin.")
    return None


def parse_ts(b):
    m = TS_RE.match(str(b))
    return pd.Timestamp(f"{m[1]} {m[2]}:{m[3]}:{m[4]}") if m else pd.NaT


def hive_label_table(f):
    f = f.copy()
    try:  # birleştirme sonrası 1.0 görünmesin
        f["hive_id"] = f["hive_id"].astype("Int64")
    except Exception:
        pass
    ct = pd.crosstab(f["hive_id"], f["label_queenless"].map({0: "ana_arili", 1: "ana_arisiz"}))
    ct = ct.reindex(columns=["ana_arili", "ana_arisiz"], fill_value=0)
    ct["toplam"] = ct.sum(axis=1)
    ct["iki_etiket_var"] = (ct["ana_arili"] > 0) & (ct["ana_arisiz"] > 0)
    return ct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"C:\beehive-sounds-kaggle")
    ap.add_argument("--csv-name", default="all_data_updated.csv")
    ap.add_argument("--audio-subdir", default="sound_files")
    ap.add_argument("--hive-col")
    ap.add_argument("--label-col")
    ap.add_argument("--file-col")
    ap.add_argument("--out", default="cikti_adim1")
    ap.add_argument("--hash", action="store_true")
    ap.add_argument("--no-audio-info", action="store_true")
    a = ap.parse_args()

    root = Path(a.root)
    audio_dir = root / a.audio_subdir
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = []

    def say(s=""):
        print(s)
        log.append(str(s))

    # ---------- CSV ----------
    df = pd.read_csv(root / a.csv_name)
    say(f"CSV satır x kolon: {df.shape}")
    say("Kolonlar: " + ", ".join(map(str, df.columns)))
    hive_c = pick_col(df, [r"hive[\s_]*(number|num|id|no)\b", r"^hive$"], a.hive_col, "Kovan")
    lab_c = pick_col(df, [r"queen[\s_]*presence"], a.label_col, "Etiket")
    file_c = pick_col(df, [r"file[\s_]*name", r"file", r"name"], a.file_col, "Dosya adı")
    dev_c = pick_col(df, [r"^device"], None, "Cihaz")
    if not (hive_c and lab_c and file_c):
        sys.exit("Kovan/etiket/dosya kolonlarından biri bulunamadı.")
    say(f"Kolonlar -> kovan: {hive_c} | etiket: {lab_c} | dosya: {file_c} | cihaz: {dev_c}")

    # ---------- Etiket ----------
    say(f"\n'{lab_c}' ham değerleri: {df[lab_c].value_counts(dropna=False).to_dict()}")
    s = df[lab_c].astype(str).str.strip().str.lower()
    present = pd.Series(np.nan, index=df.index)
    present[s.isin(PRESENT)] = 1
    present[s.isin(ABSENT)] = 0
    if present.isna().any():
        say(f"[UYARI] Tanınmayan etiket değerleri: {list(s[present.isna()].unique())[:10]}")
    say("!! KONTROL: '1 = ana arı VAR' varsayıldı; Kaggle sütun açıklamasıyla teyit edin.")
    df["hive_id"] = df[hive_c]
    df["label_queenless"] = 1 - present

    # Ayrıntılı etiketlerle tutarlılık (öneri Bölüm 2.1: ayrıntılı etiketler yalnızca tutarlıysa kullanılır)
    lower_cols = {str(c).lower(): c for c in df.columns}
    extras = []
    for name in EXTRA_LABEL_COLS:
        if name in lower_cols:
            c = lower_cols[name]
            extras.append(c)
            say(f"\n--- '{c}' dağılımı ve '{lab_c}' ile çapraz tablo ---")
            say(pd.crosstab(df[c].fillna("NaN"), df[lab_c].fillna("NaN")).to_string())

    # ---------- Kayıt (CSV satırı) anahtarı ----------
    df["base_name"] = df[file_c].astype(str).map(lambda x: Path(x).stem)
    n_dup = int(df["base_name"].duplicated(keep=False).sum())
    say(f"\nCSV satırı: {len(df)} | benzersiz kayıt adı: {df['base_name'].nunique()} | yinelenen ad içeren satır: {n_dup}")
    rec = df.drop_duplicates("base_name", keep="first").copy()
    rec["recorded_at"] = rec["base_name"].map(parse_ts)
    rec["name_suffix"] = rec["base_name"].str.extract(r"_(\d+)$")[0]

    # ---------- WAV segmentleri ----------
    if not audio_dir.exists():
        sys.exit(f"{audio_dir} bulunamadı.")
    rows = []
    for p in sorted(audio_dir.rglob("*.wav")):
        if not p.is_file():
            continue
        m = SEG_RE.match(p.stem)
        rows.append({"wav_path": str(p), "wav_name": p.name,
                     "base_name": m["base"] if m else p.stem,
                     "segment_idx": int(m["seg"]) if m else np.nan,
                     "pattern_ok": bool(m)})
    seg = pd.DataFrame(rows)
    if seg.empty:
        sys.exit("WAV bulunamadı.")
    say(f"\nToplam .wav segment: {len(seg)} | '__segmentN' kalıbına uymayan: {int((~seg['pattern_ok']).sum())}")

    keep = ["base_name", "hive_id", "label_queenless"] + extras + ([dev_c] if dev_c else [])
    keep = list(dict.fromkeys(keep))
    seg = seg.merge(rec[keep], on="base_name", how="left", indicator=True)
    seg["matched"] = seg["_merge"] == "both"
    seg = seg.drop(columns="_merge")
    cnt = seg.groupby("base_name").size()
    rec["n_segments"] = rec["base_name"].map(cnt).fillna(0).astype(int)

    say(f"CSV'de karşılığı olan segment: {int(seg['matched'].sum())} | yetim (CSV'de karşılığı yok): {int((~seg['matched']).sum())}")
    say(f"En az 1 segmenti olan CSV kaydı: {int((rec['n_segments'] > 0).sum())} / {len(rec)} | segmenti hiç olmayan: {int((rec['n_segments'] == 0).sum())}")
    say("Kayıt başına segment sayısı: " + str(rec.loc[rec["n_segments"] > 0, "n_segments"].describe().round(2).to_dict()))
    say("Kayıt başına segment sayısı dağılımı (segment sayısı: kayıt adedi): "
        + str(rec.loc[rec["n_segments"] > 0, "n_segments"].value_counts().sort_index().to_dict()))
    nos = rec[rec["n_segments"] == 0]
    if len(nos):
        say(f"\nSEGMENTİ OLMAYAN {len(nos)} kaydın kovan x etiket dağılımı (analiz dışı kalacak):")
        say(hive_label_table(nos).to_string())
        say(f"Bu kayıtların zaman aralığı: {nos['recorded_at'].min()} -> {nos['recorded_at'].max()}")
    if (~seg["matched"]).any():
        say("Yetim segment örnekleri: " + str(seg.loc[~seg["matched"], "wav_name"].head(5).tolist()))

    # ---------- Kovan x etiket (iki düzey) ----------
    rec_m = rec[rec["n_segments"] > 0]
    seg_m = seg[seg["matched"]]
    t_rec, t_seg = hive_label_table(rec_m), hive_label_table(seg_m)
    say("\nKOVAN x ETİKET - KAYIT düzeyi (segmenti olan CSV satırları):")
    say(t_rec.to_string())
    say("\nKOVAN x ETİKET - SEGMENT düzeyi (eğitim/test örneği sayısı):")
    say(t_seg.to_string())
    say(f"\nKovan kimlikleri: {sorted(rec_m['hive_id'].dropna().unique().tolist())}")
    ok = t_seg.index[t_seg["iki_etiket_var"]].tolist()
    say(f"Leave-one-hive-out teste uygun kovanlar (iki etiket de var): {ok}")
    say(f"Segment düzeyinde sınıf oranı (ana arısız): {seg_m['label_queenless'].mean():.3f}")

    # ---------- Dosya adı son eki nedir? (kovan mı, cihaz mı?) ----------
    say("\nDosya adındaki son ek (_1, _2 ...) x kovan numarası:")
    say(pd.crosstab(rec["name_suffix"].fillna("yok"), rec["hive_id"].fillna(-1)).to_string())
    if dev_c:
        say(f"\nDosya adındaki son ek x '{dev_c}':")
        say(pd.crosstab(rec["name_suffix"].fillna("yok"), rec[dev_c].fillna("NaN")).to_string())

    # ---------- Zaman (gün etkisi) ----------
    g = rec_m.groupby(["hive_id", "label_queenless"])["recorded_at"].agg(["min", "max", "count"])
    say("\nKovan/etiket bazında kayıt zamanı (dosya adından) - gün etkisi kontrolü:")
    say(g.to_string())

    # ---------- Ses başlıkları (soundfile yoksa yerleşik 'wave' modülüyle) ----------
    if not a.no_audio_info:
        try:
            import soundfile as sf

            def rd(p):
                i = sf.info(p)
                return i.samplerate, i.channels, i.duration
            say("\n(Ses başlıkları 'soundfile' ile okunuyor)")
        except ImportError:
            import wave

            def rd(p):
                with wave.open(p, "rb") as w:
                    return w.getframerate(), w.getnchannels(), w.getnframes() / w.getframerate()
            say("\n(soundfile kurulu değil; ses başlıkları yerleşik 'wave' modülüyle okunuyor)")
        sr, ch, du = [], [], []
        for p in seg["wav_path"]:
            try:
                r_, c_, d_ = rd(p)
            except Exception:
                r_, c_, d_ = np.nan, np.nan, np.nan
            sr.append(r_); ch.append(c_); du.append(d_)
        seg["sr"], seg["channels"], seg["duration_s"] = sr, ch, du
        say(f"Örnekleme frekansı: {seg['sr'].value_counts(dropna=False).to_dict()}")
        say(f"Kanal sayısı: {seg['channels'].value_counts(dropna=False).to_dict()}")
        say("Segment süresi (sn): " + str(seg["duration_s"].describe().round(2).to_dict()))
        say(f"Okunamayan segment: {int(seg['sr'].isna().sum())}")

    # ---------- Birebir yinelenen dosyalar ----------
    if a.hash:
        hs = {}
        for p in seg["wav_path"]:
            h = hashlib.md5(Path(p).read_bytes()).hexdigest()
            hs.setdefault(h, []).append(p)
        d = {h: v for h, v in hs.items() if len(v) > 1}
        say(f"\nBirebir aynı içerikli segment grubu: {len(d)}")
        for h, v in list(d.items())[:10]:
            say(f"  {h[:8]}: {[Path(x).name for x in v]}")

    # ---------- Kaydet ----------
    seg.to_csv(out / "segment_envanter.csv", index=False, encoding="utf-8-sig")
    rec.to_csv(out / "kayit_envanter.csv", index=False, encoding="utf-8-sig")
    t_rec.to_csv(out / "kovan_etiket_kayit.csv", encoding="utf-8-sig")
    t_seg.to_csv(out / "kovan_etiket_segment.csv", encoding="utf-8-sig")
    (out / "envanter_raporu.txt").write_text("\n".join(log), encoding="utf-8")
    say(f"\nKaydedildi -> {out.resolve()}")


if __name__ == "__main__":
    main()