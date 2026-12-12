#!/usr/bin/env python3
"""
10 - ANALİZ 2: Kovan ve cihaz kimliği tahmini
Soru: Elimizdeki MFCC özellikleri, ana arı durumunu değil, sesin HANGİ KOVANDAN (ve hangi CİHAZDAN)
      geldiğini ne kadar iyi söylüyor?  Yüksekse özellikler kovana özgü güçlü bir iz taşıyor demektir
      ve H2'deki yüksek başarının bir kısmı ana arısızlığı değil kovanı tanımaktan gelebilir.
Bu bir kovan sınıflandırma sistemi DEĞİL; yalnızca mevcut özelliklerin kimlik taşıyıp taşımadığını kontrol eder.

Görevler:
  1) Kovan kimliği | kayıt gruplu 5 kat   : H2'ye benzer (komşu kayıtlar eğitimde, ama aynı kayıt değil)
  2) Kovan kimliği | zaman sırası          : her kovanın ilk %70 kaydı eğitim, son %30 kaydı test
  3) Kovan kimliği | yalnızca ana arılı    : etiket sabit; kimlik yine de ayırt ediliyor mu?
  4) Kovan kimliği | yalnızca ana arısız   : aynı soru, ana arısız kayıtlar için
  5) Cihaz kimliği | kayıt gruplu 5 kat
  6) Cihaz kimliği | bir kovan dışarıda     : model hiç görmediği kovanın hangi cihazla kaydedildiğini bulabiliyor mu?
  7) Hangi kovana benziyor: bir kovan dışarıda, kalan üç kovanın kimliği tahmin edilir; dışarıdaki kovan
     kimin gibi görünüyor?  (kardeş = aynı cihaz/başka dalga, ikiz = aynı dalga/başka cihaz, karşıt = ikisi de farklı)
Her görev RF ve doğrusal SVM ile; pencere ve kayıt (çoğunluk oyu) düzeyinde raporlanır.
"Şans düzeyi", test satırlarında her zaman en sık sınıfı tahmin etmenin doğruluğudur.

Kullanım:
    python 10_kimlik_testi.py --hizli      # kısa deneme
    python 10_kimlik_testi.py              # tam koşu (birkaç-on dk)
    python 10_kimlik_testi.py --drop-c0    # c0 (ses seviyesi) çıkarılmış özelliklerle
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore", category=ConvergenceWarning)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

WAVE = {3: "A", 5: "A", 1: "B", 4: "B"}  # ana arısız kayıtların yapıldığı dönem (A: 8-9 Haziran, B: 25-27 Haziran)
ALL_FEATURES = [f"mfcc{k:02d}_{s}" for s in ("mean", "std") for k in range(13)]


def make_model(name, fast, seed):
    if name == "RF":
        return RandomForestClassifier(n_estimators=30 if fast else 100, max_depth=14,
                                      min_samples_leaf=5, random_state=seed, n_jobs=-1)
    return LinearSVC(C=0.5, dual="auto", max_iter=5000, random_state=seed)


def fit_predict(name, Xtr, ytr, Xte, fast, seed):
    sc = StandardScaler()
    clf = make_model(name, fast, seed).fit(sc.fit_transform(Xtr), ytr)
    return clf.predict(sc.transform(Xte))


def cv_splits(df, ycol, seed):
    X = np.zeros(len(df))
    sp = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    return [(tr, te) for tr, te in sp.split(X, df[ycol].to_numpy(), df["base_name"].to_numpy())]


def chrono_splits(df):
    rec = df.drop_duplicates("base_name")[["base_name", "hive_id", "recorded_at"]]
    train_ids = set()
    for _, g in rec.groupby("hive_id"):
        g = g.sort_values("recorded_at")
        train_ids |= set(g["base_name"].iloc[: int(round(0.7 * len(g)))])
    m = df["base_name"].isin(train_ids).to_numpy()
    return [(np.where(m)[0], np.where(~m)[0])]


def loho_splits(df):
    return [(np.where(df["hive_id"].to_numpy() != h)[0], np.where(df["hive_id"].to_numpy() == h)[0])
            for h in sorted(df["hive_id"].unique())]


def run_task(df, feats, ycol, splits, model, fast, seed):
    X = df[feats].to_numpy(dtype=np.float64)
    y = df[ycol].to_numpy()
    pred = np.full(len(df), -999)
    for tr, te in splits:
        pred[te] = fit_predict(model, X[tr], y[tr], X[te], fast, seed)
    t = pred != -999
    yt, pt = y[t], pred[t]
    chance = pd.Series(yt).value_counts(normalize=True).iloc[0]
    d = pd.DataFrame({"b": df["base_name"].to_numpy()[t], "y": yt, "p": pt})
    rec = d.groupby("b").agg(y=("y", "first"), p=("p", lambda s: s.value_counts().idxmax()))
    classes = sorted(np.unique(yt))
    return {"n_pencere": int(t.sum()), "n_kayit": int(len(rec)), "sans": float(chance),
            "dogruluk_pencere": float((yt == pt).mean()),
            "dengeli_dogruluk_pencere": float(balanced_accuracy_score(yt, pt)),
            "dogruluk_kayit": float((rec["y"] == rec["p"]).mean()),
            "cm": pd.DataFrame(confusion_matrix(yt, pt, labels=classes),
                               index=[f"gercek_{c}" for c in classes], columns=[f"tahmin_{c}" for c in classes])}


def similarity_task(df, feats, model, fast, seed, only_label=None):
    """Bir kovan dışarıda; kalan kovanların kimliği öğrenilir; dışarıdaki kovan hangisine benzetilir?"""
    d = df if only_label is None else df[df["label_queenless"] == only_label]
    hive_dev = d.drop_duplicates("hive_id").set_index("hive_id")["device"].to_dict()
    rows = []
    for h in sorted(d["hive_id"].unique()):
        tr, te = d[d["hive_id"] != h], d[d["hive_id"] == h]
        pred = fit_predict(model, tr[feats].to_numpy(dtype=np.float64), tr["hive_id"].to_numpy(),
                           te[feats].to_numpy(dtype=np.float64), fast, seed)
        sh = pd.Series(pred).value_counts(normalize=True)
        same_dev = lambda k: hive_dev[k] == hive_dev[h]
        same_wave = lambda k: WAVE[k] == WAVE[h]
        row = {"test_kovani": h, "cihaz": hive_dev[h], "dalga": WAVE[h], "model": model,
               "etiket_alt_kumesi": "hepsi" if only_label is None else ("yalnizca_ana_arili" if only_label == 0 else "yalnizca_ana_arisiz"),
               "kardes_ayni_cihaz": float(sum(v for k, v in sh.items() if same_dev(k) and not same_wave(k))),
               "ikiz_ayni_dalga": float(sum(v for k, v in sh.items() if same_wave(k) and not same_dev(k))),
               "karsit": float(sum(v for k, v in sh.items() if not same_dev(k) and not same_wave(k)))}
        for k in sorted(hive_dev):
            if k != h:
                row[f"kovan_{k}_gibi"] = float(sh.get(k, 0.0))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=r"cikti_adim2\ozellikler_mfcc.csv")
    ap.add_argument("--out", default=None)
    ap.add_argument("--drop-c0", action="store_true")
    ap.add_argument("--hizli", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    tag = "analiz2" + ("_c0siz" if a.drop_c0 else "") + ("_hizli" if a.hizli else "")
    out = Path(a.out) if a.out else Path("cikti_adim4") / tag
    out.mkdir(parents=True, exist_ok=True)
    log = []

    def say(s=""):
        print(s, flush=True)
        log.append(str(s))

    t0 = time.time()
    df = pd.read_csv(a.features)
    feats = [c for c in ALL_FEATURES if not (a.drop_c0 and c.startswith("mfcc00_"))]
    if a.hizli:
        rng = np.random.default_rng(0)
        ids = []
        for _, g in df.drop_duplicates("base_name").groupby(["hive_id", "label_queenless"]):
            arr = g["base_name"].to_numpy()
            ids += list(rng.choice(arr, size=min(len(arr), max(8, int(round(0.15 * len(arr))))), replace=False))
        df = df[df["base_name"].isin(ids)].reset_index(drop=True)
    say(f"=== {tag} | pencere: {len(df)} | kayıt: {df['base_name'].nunique()} | özellik: {len(feats)} "
        f"({'c0 çıkarıldı' if a.drop_c0 else 'c0 dahil'}) ===")

    tasks = [
        ("1) Kovan kimliği | kayıt gruplu 5 kat", df, "hive_id", lambda d: cv_splits(d, "hive_id", a.seed)),
        ("2) Kovan kimliği | zaman sırası (ilk %70 -> son %30)", df, "hive_id", chrono_splits),
        ("3) Kovan kimliği | yalnızca ana arılı kayıtlar", df[df["label_queenless"] == 0].reset_index(drop=True),
         "hive_id", lambda d: cv_splits(d, "hive_id", a.seed)),
        ("4) Kovan kimliği | yalnızca ana arısız kayıtlar", df[df["label_queenless"] == 1].reset_index(drop=True),
         "hive_id", lambda d: cv_splits(d, "hive_id", a.seed)),
        ("5) Cihaz kimliği | kayıt gruplu 5 kat", df, "device", lambda d: cv_splits(d, "device", a.seed)),
        ("6) Cihaz kimliği | bir kovan dışarıda (yeni kovanda cihaz)", df, "device", loho_splits),
    ]
    rows, cms = [], []
    for name, d, ycol, split_fn in tasks:
        splits = split_fn(d)
        for model in ("RF", "SVM"):
            r = run_task(d, feats, ycol, splits, model, a.hizli, a.seed)
            cms.append((name, model, r.pop("cm")))
            rows.append({"gorev": name, "model": model, **r})
            say(f"{name} | {model}: şans {r['sans']:.3f} | pencere doğruluğu {r['dogruluk_pencere']:.3f} | "
                f"dengeli {r['dengeli_dogruluk_pencere']:.3f} | kayıt doğruluğu {r['dogruluk_kayit']:.3f} "
                f"(n_pencere={r['n_pencere']}, n_kayıt={r['n_kayit']})")
    res = pd.DataFrame(rows)
    res.to_csv(out / "kimlik_tablosu.csv", index=False, encoding="utf-8-sig")

    sim = pd.concat([similarity_task(df, feats, m, a.hizli, a.seed, lab)
                     for lab in (None, 0) for m in ("RF", "SVM")], ignore_index=True)
    sim.to_csv(out / "benzerlik_tablosu.csv", index=False, encoding="utf-8-sig")
    say("\n=== 7) HANGİ KOVANA BENZİYOR? (bir kovan dışarıda; pencerelerin yüzde kaçı hangi gruba benzetildi) ===")
    say("kardeş = aynı cihaz, başka dalga | ikiz = aynı dalga (aynı günlerde ana arısız), başka cihaz | karşıt = ikisi de farklı")
    show = sim.copy()
    for c in ("kardes_ayni_cihaz", "ikiz_ayni_dalga", "karsit"):
        show[c] = (show[c] * 100).round(1)
    say(show[["etiket_alt_kumesi", "model", "test_kovani", "cihaz", "dalga", "kardes_ayni_cihaz", "ikiz_ayni_dalga", "karsit"]].to_string(index=False))

    say("\n=== KARIŞIKLIK TABLOLARI (satır = gerçek, sütun = tahmin; pencere düzeyi) ===")
    for name, model, cm in cms:
        if name[0] in "1236":
            say(f"\n{name} | {model}\n{cm.to_string()}")
    say("\nOKUMA REHBERİ: doğruluk şans düzeyinin çok üstündeyse özellikler o kimliği taşıyor demektir.")
    say("Bu, modelin ana arı etiketi yerine kimliği kullandığını TEK BAŞINA kanıtlamaz; LOHO/H2 farkıyla birlikte yorumlanır.")
    say(f"\nToplam süre: {(time.time()-t0)/60:.1f} dk | Kaydedildi -> {out.resolve()}")
    (out / "kimlik_raporu.txt").write_text("\n".join(log), encoding="utf-8")


if __name__ == "__main__":
    main()