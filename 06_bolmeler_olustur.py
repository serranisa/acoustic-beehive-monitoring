#!/usr/bin/env python3
"""
ADIM 2b - Veri bölmeleri (kovan bazlı değerlendirme şemaları)
Girdi : cikti_adim2/ozellikler_mfcc.csv  (05 numaralı betiğin çıktısı; yalnızca kimlik sütunları okunur)
Çıktı : cikti_adim2/bolme_kayit_tablosu.csv   (her satır = bir ham kayıt; hangi şemada hangi parçada olduğu)
        cikti_adim2/bolme_raporu.txt          (her katın sınıf sayıları ve sızıntı kontrolleri)

Şemalar:
  1) LOHO  : leave-one-hive-out (ANA ANALİZ). Her seferinde bir kovanın tüm kayıtları test.
  2) LODO  : leave-one-device-out (ek). Cihaz 1 <-> cihaz 2. Yeni CİHAZa genellenebilirlik.
  3) BLOK  : zaman bloğu doğrulaması (ek). A={3,5} (5-14 Haziran) <-> B={1,4} (14 Haziran-15 Temmuz).
  4) H2    : aynı kovandan rastgele ayrılan test (yalnızca H2 karşılaştırması). Bölme PENCERE değil
             HAM KAYIT düzeyinde; (kovan, etiket) bazında tabakalı; tekrarlı.
Hiçbir şemada aynı ham kaydın pencereleri hem eğitimde hem testte bulunmaz (betik bunu doğrular).
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BLOCKS = {"A": [3, 5], "B": [1, 4]}  # 04 çıktısındaki kayıt tarihlerine göre
ID_COLS = ["base_name", "hive_id", "device", "label_queenless", "window_idx"]


def fold_row(w, test_mask, name):
    tr, te = w[~test_mask], w[test_mask]

    def cnt(d, lab):
        return int((d["label_queenless"] == lab).sum())

    rec_tr = tr.drop_duplicates("base_name")
    rec_te = te.drop_duplicates("base_name")
    return {
        "kat": name,
        "egitim_kayit_arili": cnt(rec_tr, 0), "egitim_kayit_arisiz": cnt(rec_tr, 1),
        "test_kayit_arili": cnt(rec_te, 0), "test_kayit_arisiz": cnt(rec_te, 1),
        "egitim_pencere_arili": cnt(tr, 0), "egitim_pencere_arisiz": cnt(tr, 1),
        "test_pencere_arili": cnt(te, 0), "test_pencere_arisiz": cnt(te, 1),
        "kayit_sizintisi": len(set(tr["base_name"]) & set(te["base_name"])),
        "iki_sinif_test": bool(te["label_queenless"].nunique() == 2),
        "iki_sinif_egitim": bool(tr["label_queenless"].nunique() == 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=r"cikti_adim2\ozellikler_mfcc.csv")
    ap.add_argument("--out", default="cikti_adim2")
    ap.add_argument("--h2-repeats", type=int, default=5)
    ap.add_argument("--h2-test-frac", type=float, default=0.2)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = []

    def say(s=""):
        print(s)
        log.append(str(s))

    w = pd.read_csv(a.features, usecols=[c for c in ID_COLS if c != "device"] +
                    (["device"] if "device" in pd.read_csv(a.features, nrows=0).columns else []))
    has_dev = "device" in w.columns
    say(f"Pencere: {len(w)} | ham kayıt: {w['base_name'].nunique()} | kovanlar: {sorted(w['hive_id'].unique().tolist())}"
        + (f" | cihazlar: {sorted(w['device'].unique().tolist())}" if has_dev else ""))

    # ---- kayıt düzeyi tablo ----
    keep = ["base_name", "hive_id", "label_queenless"] + (["device"] if has_dev else [])
    rec = w.drop_duplicates("base_name")[keep].copy()
    rec["n_pencere"] = rec["base_name"].map(w.groupby("base_name").size())
    rec["loho_kat"] = rec["hive_id"]
    if has_dev:
        rec["lodo_kat"] = rec["device"]
    rec["blok"] = rec["hive_id"].map({h: b for b, hs in BLOCKS.items() for h in hs})

    # ---- 4) H2: ham kayıt düzeyinde, (kovan, etiket) bazında tabakalı rastgele bölme ----
    for r in range(a.h2_repeats):
        rng = np.random.default_rng(1000 + r)
        col = f"h2_r{r}"
        rec[col] = "egitim"
        for _, g in rec.groupby(["hive_id", "label_queenless"]):
            ids = g["base_name"].to_numpy().copy()
            rng.shuffle(ids)
            n_test = max(1, math.ceil(a.h2_test_frac * len(ids))) if len(ids) > 1 else 0
            rec.loc[rec["base_name"].isin(ids[:n_test]), col] = "test"
    rec.to_csv(out / "bolme_kayit_tablosu.csv", index=False, encoding="utf-8")

    wm = w.merge(rec[["base_name"] + [c for c in rec.columns if c.startswith(("h2_r", "blok"))]], on="base_name")

    def table(rows):
        t = pd.DataFrame(rows).set_index("kat")
        say(t.to_string())
        bad = t[(t["kayit_sizintisi"] > 0) | (~t["iki_sinif_test"]) | (~t["iki_sinif_egitim"])]
        say("-> KONTROL: sızıntı yok, her katta eğitim ve testte iki sınıf var." if bad.empty
            else f"-> UYARI: sorunlu katlar: {list(bad.index)}")

    say("\n=== 1) LOHO (ana analiz): her kat = test edilen kovan ===")
    table([fold_row(w, w["hive_id"] == h, f"kovan_{h}") for h in sorted(w["hive_id"].unique())])

    if has_dev:
        say("\n=== 2) LODO (ek): her kat = test edilen cihaz ===")
        table([fold_row(w, w["device"] == d, f"cihaz_{d}") for d in sorted(w["device"].unique())])

    say("\n=== 3) Zaman bloğu (ek): A={3,5} <-> B={1,4} ===")
    blk = wm["blok"]
    table([fold_row(wm, blk == "B", "egit_A_test_B"), fold_row(wm, blk == "A", "egit_B_test_A")])

    say(f"\n=== 4) H2: aynı kovandan rastgele (kayıt düzeyinde), {a.h2_repeats} tekrar, test oranı {a.h2_test_frac} ===")
    table([fold_row(wm, wm[f"h2_r{r}"] == "test", f"tekrar_{r}") for r in range(a.h2_repeats)])

    say("\nNOT: Hiperparametre seçimi yalnızca EĞİTİM kovanları içinde yapılacak (iç içe leave-one-hive-out); "
        "test katı model/eşik seçiminde kullanılmayacak.")
    (out / "bolme_raporu.txt").write_text("\n".join(log), encoding="utf-8")
    say(f"\nKaydedildi -> {out.resolve()}")


if __name__ == "__main__":
    main()