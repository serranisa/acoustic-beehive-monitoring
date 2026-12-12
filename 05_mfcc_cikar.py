#!/usr/bin/env python3
"""
ADIM 2a - Ses ön işleme ve MFCC çıkarımı
Girdi : cikti_adim1/segment_envanter.csv  (04 numaralı betiğin çıktısı)
Çıktı : cikti_adim2/ozellikler_mfcc.csv   (her satır = bir ses penceresi)
        cikti_adim2/mfcc_ayarlar.json     (kullanılan tüm parametreler)
        cikti_adim2/mfcc_raporu.txt

İşlem hattı (ESP32'de C/C++ ile birebir kurulabilecek şekilde seçildi):
  tek kanal -> ortak örnekleme frekansına yeniden örnekleme -> sabit uzunluklu pencereler (örtüşmesiz)
  -> pencere içinde: Hann pencereli STFT (center=False) -> mel güç spektrogramı -> log10 (top_db YOK)
  -> DCT-II (ortonormal) -> n_mfcc katsayı -> katsayıların zaman boyunca ortalaması ve standart sapması.
Normalizasyon burada YAPILMAZ; yalnızca eğitim verisinden hesaplanıp eğitim aşamasında uygulanacak.

Kullanım:
    python -m pip install librosa
    python 05_mfcc_cikar.py --limit 40      # önce küçük deneme (süreyi ölçmek için)
    python 05_mfcc_cikar.py                 # tam çalıştırma
"""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})--(\d{2})-(\d{2})-(\d{2})")
META_COLS = ["wav_name", "base_name", "segment_idx", "hive_id", "device",
             "label_queenless", "queen acceptance", "queen status", "target"]
SILENT_RMS = 1e-4  # yaklaşık -80 dBFS altı: sessiz pencere işareti (elenmez, yalnızca işaretlenir)


def feature_names(n_mfcc):
    return [f"mfcc{k:02d}_{s}" for s in ("mean", "std") for k in range(n_mfcc)]


def process_segment(task):
    """Bir WAV segmentini pencerelere bölüp her pencere için MFCC özetini döndürür."""
    wav_path, cfg = task
    try:
        import librosa
        import soundfile as sf

        y, sr0 = sf.read(wav_path, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr0 != cfg["sr"]:
            y = librosa.resample(y, orig_sr=sr0, target_sr=cfg["sr"])
        win = int(round(cfg["win_s"] * cfg["sr"]))
        out = []
        for w in range(len(y) // win):
            x = y[w * win:(w + 1) * win]
            rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
            peak = float(np.max(np.abs(x)))
            clip = float(np.mean(np.abs(x) >= 0.999))
            S = librosa.feature.melspectrogram(
                y=x, sr=cfg["sr"], n_fft=cfg["n_fft"], hop_length=cfg["hop"],
                n_mels=cfg["n_mels"], fmin=cfg["fmin"], fmax=cfg["fmax"],
                center=False, power=2.0)
            logS = librosa.power_to_db(S, ref=1.0, amin=1e-10, top_db=None)
            m = librosa.feature.mfcc(S=logS, n_mfcc=cfg["n_mfcc"])
            out.append((w, rms, peak, clip, np.concatenate([m.mean(axis=1), m.std(axis=1)])))
        return out, None
    except Exception as e:
        return [], f"{type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg-csv", default=r"cikti_adim1\segment_envanter.csv")
    ap.add_argument("--out", default="cikti_adim2")
    ap.add_argument("--sr", type=int, default=16000, help="hedef örnekleme frekansı (Hz)")
    ap.add_argument("--win-s", type=float, default=10.0, help="pencere uzunluğu (sn), örtüşmesiz")
    ap.add_argument("--n-mfcc", type=int, default=13)
    ap.add_argument("--n-fft", type=int, default=1024)
    ap.add_argument("--hop", type=int, default=512)
    ap.add_argument("--n-mels", type=int, default=40)
    ap.add_argument("--fmin", type=float, default=20.0)
    ap.add_argument("--fmax", type=float, default=None, help="varsayılan: sr/2")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, default=0, help="yalnızca rastgele N segment işle (deneme için)")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(sr=a.sr, win_s=a.win_s, n_mfcc=a.n_mfcc, n_fft=a.n_fft, hop=a.hop,
               n_mels=a.n_mels, fmin=a.fmin, fmax=a.fmax or a.sr / 2)
    log = []

    def say(s=""):
        print(s)
        log.append(str(s))

    seg = pd.read_csv(a.seg_csv, encoding="utf-8-sig")
    seg = seg[seg["matched"].astype(bool) & seg["label_queenless"].notna()].copy()
    seg["hive_id"] = seg["hive_id"].astype(int)
    seg["label_queenless"] = seg["label_queenless"].astype(int)
    if a.limit:
        seg = seg.sample(min(a.limit, len(seg)), random_state=0)
    recs = seg.to_dict("records")
    say(f"İşlenecek segment: {len(recs)} | işçi sayısı: {a.workers}")
    say(f"Ayarlar: {cfg}")

    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, res in enumerate(ex.map(process_segment, [(r["wav_path"], cfg) for r in recs], chunksize=4), 1):
            results.append(res)
            if i % 200 == 0 or i == len(recs):
                el = time.time() - t0
                say(f"  {i}/{len(recs)} segment | geçen {el/60:.1f} dk | kalan ~{el/i*(len(recs)-i)/60:.1f} dk")

    names = feature_names(a.n_mfcc)
    meta_present = [c for c in META_COLS if c in seg.columns]
    rows, errors = [], []
    for r, (wins, err) in zip(recs, results):
        if err:
            errors.append((r["wav_name"], err))
            continue
        m = TS_RE.match(str(r["base_name"]))
        rec_at = f"{m[1]} {m[2]}:{m[3]}:{m[4]}" if m else ""
        for (w, rms, peak, clip, feats) in wins:
            row = {c: r[c] for c in meta_present}
            row.update(window_idx=w, recorded_at=rec_at, rms=rms, peak=peak, clip_frac=clip)
            row.update(zip(names, feats))
            rows.append(row)
    df = pd.DataFrame(rows).rename(columns={"queen acceptance": "queen_acceptance", "queen status": "queen_status"})
    df["is_silent"] = df["rms"] < SILENT_RMS
    df.to_csv(out / "ozellikler_mfcc.csv", index=False, float_format="%.6g", encoding="utf-8")
    (out / "mfcc_ayarlar.json").write_text(json.dumps(
        dict(cfg, center=False, window="hann", power=2.0, log="10*log10(max(S,1e-10)), top_db=None",
             dct="DCT-II ortonormal", ozet="katsayıların zaman boyunca ortalaması ve std (ddof=0)",
             sessiz_esik_rms=SILENT_RMS, ozellik_sayisi=len(names), librosa_ile_cikarildi=True),
        ensure_ascii=False, indent=2), encoding="utf-8")

    say(f"\nToplam pencere: {len(df)} | özellik sayısı: {len(names)} | hata alan segment: {len(errors)}")
    for n, e in errors[:5]:
        say(f"  HATA {n}: {e}")
    if len(df):
        t = df.groupby(["hive_id", "label_queenless"]).size().unstack(fill_value=0)
        t.columns = ["ana_arili" if c == 0 else "ana_arisiz" for c in t.columns]
        say("\nPencere sayısı (kovan x etiket):")
        say(t.to_string())
        say(f"\nSessiz pencere (rms < {SILENT_RMS}): {int(df['is_silent'].sum())} | kırpılma içeren pencere: {int((df['clip_frac'] > 0).sum())}")
        say(f"Özelliklerde NaN/inf: {int((~np.isfinite(df[names].to_numpy())).sum())}")
        say("rms özeti: " + str(df["rms"].describe().round(5).to_dict()))
        if "device" in df.columns:
            g = df.groupby(["device", "hive_id", "label_queenless"]).agg(
                pencere=("rms", "size"), rms_ort=("rms", "mean"), rms_std=("rms", "std"),
                kirpilan_pencere=("clip_frac", lambda x: int((x > 0).sum())))
            say("\nCihaz / kovan / etiket bazında ses seviyesi (rms) ve kırpılma (cihaz etkisi kontrolü):")
            say(g.round(4).to_string())
    say(f"\nToplam süre: {(time.time()-t0)/60:.1f} dk | Kaydedildi -> {out.resolve()}")
    (out / "mfcc_raporu.txt").write_text("\n".join(log), encoding="utf-8")


if __name__ == "__main__":
    main()