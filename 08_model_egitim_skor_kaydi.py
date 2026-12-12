#!/usr/bin/env python3
"""
08 - DENEY KOŞUCUSU (skor kaydeden sürüm)
Hocanın istediği altı analizin ortak altyapısı. 07'nin protokolünü AYNEN uygular, ek olarak:
  * Her test penceresinin modelden aldığı SKORU kaydeder  (AUC, skor dağılımı, kovan bazlı karşılaştırma için)
  * Eğitim kovanları içindeki iç doğrulama (OOF) skorlarını kaydeder (karar kuralı seçimi için)
  * Kat kat çalışır, her kat bitince diske yazar; yarıda kesilirse kaldığı yerden devam eder
  * Seçenekler: --drop-c0 (c0 çıkar), --exclude-rejected (reddedilen ana arı kayıtlarını çıkar), --hizli (duman testi)
DÜZELTME (07'ye göre): ardışık karar için pencereler artık ZAMAN SIRASINA göre dizilir
  (kayıt -> segment_idx -> window_idx). 07'de segment_idx sıralamada yoktu.

Kullanım:
    python 08_deney_kosucusu.py --hizli            # ~1-3 dk, hatasız çalışıyor mu diye
    python 08_deney_kosucusu.py                    # temel koşu (LOHO + H2, RF + SVM)
    python 08_deney_kosucusu.py --drop-c0          # c0'sız
    python 08_deney_kosucusu.py --exclude-rejected # reddedilen ana arı kayıtları hariç
Çıktı: cikti_adim4/<etiket>/ altında skorlar/, kat_sonuclari.csv, config.json, kosu_raporu.txt
"""
import argparse
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

warnings.filterwarnings("ignore", category=ConvergenceWarning)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ALL_FEATURES = [f"mfcc{k:02d}_{s}" for s in ("mean", "std") for k in range(13)]
WIN_SECONDS = 10.0
CANDIDATE_N = [1, 3, 5, 6]
CANDIDATE_THRESHOLDS = [0.35, 0.45, 0.50, 0.55, 0.65]
META_COLS = ["base_name", "wav_name", "segment_idx", "window_idx", "hive_id", "device",
             "label_queenless", "queen_status", "recorded_at"]


# ----------------------------------------------------------------- modeller
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def get_param_grids(fast=False):
    if fast:  # yalnızca duman testi için
        return {"RF": [{"n_estimators": 20, "max_depth": 6, "min_samples_leaf": 5},
                       {"n_estimators": 20, "max_depth": 10, "min_samples_leaf": 2}],
                "SVM": [{"kernel": "linear", "C": 0.5},
                        {"kernel": "rbf", "C": 1.0, "gamma": "scale"}]}
    rf = [{"n_estimators": n, "max_depth": d, "min_samples_leaf": leaf}
          for n, d, leaf in itertools.product([50, 100], [6, 10, 14], [2, 5])]
    svm = [{"kernel": "linear", "C": 0.5}, {"kernel": "linear", "C": 1.0},
           {"kernel": "rbf", "C": 1.0, "gamma": "scale"}, {"kernel": "rbf", "C": 2.0, "gamma": "scale"},
           {"kernel": "rbf", "C": 1.0, "gamma": 0.05}]
    return {"RF": rf, "SVM": svm}


def build_estimator(name, p, seed=42, n_jobs=-1):
    if name == "RF":
        return RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                      min_samples_leaf=p["min_samples_leaf"], class_weight="balanced",
                                      random_state=seed, n_jobs=n_jobs)
    if p["kernel"] == "linear":
        return LinearSVC(C=p["C"], class_weight="balanced", dual="auto", max_iter=5000, random_state=seed)
    return SVC(kernel="rbf", C=p["C"], gamma=p["gamma"], class_weight="balanced",
               cache_size=2000, max_iter=15000, random_state=seed)


def predict_scores(clf, X):
    """(skor, ham). RF: olasılık. SVM: karar değeri ve onun sigmoid'i (0 -> 0.50)."""
    if hasattr(clf, "predict_proba"):
        p = clf.predict_proba(X)[:, 1]
        return p, p
    raw = clf.decision_function(X)
    return sigmoid(raw), raw


def compute_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
            "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
            "fpr": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
            "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


# ------------------------------------------------- ardışık karar (DÜZELTİLMİŞ sıralama)
def rolled(df_sub, probs, n_win):
    """Pencereleri kayıt içinde zaman sırasına dizer, son n_win pencerenin skor ortalamasını hesaplar."""
    w = df_sub[["hive_id", "base_name", "recorded_at", "segment_idx", "window_idx", "label_queenless"]].copy()
    w["prob"] = probs
    w = w.sort_values(["hive_id", "recorded_at", "base_name", "segment_idx", "window_idx"]).reset_index(drop=True)
    w["pos"] = w.groupby("base_name", sort=False).cumcount()
    w["roll"] = w.groupby("base_name", sort=False)["prob"].transform(
        lambda s: s.rolling(window=n_win, min_periods=1).mean())
    return w


def decide(w, th, n_win):
    pred = (w["roll"].to_numpy() >= th).astype(int)
    y = w["label_queenless"].to_numpy()
    hit = w[(y == 1) & (pred == 1)]
    delay = float(((hit.groupby("base_name")["pos"].min() + 1) * WIN_SECONDS).mean()) if len(hit) else float(n_win * WIN_SECONDS)
    return y, pred, delay


# ----------------------------------------------------------- iç doğrulama
def _fit_inner(X, y, i_tr, i_val, model, params, seed):
    if len(np.unique(y[i_tr])) < 2:
        return i_val, None
    sc = StandardScaler()
    clf = build_estimator(model, params, seed=seed, n_jobs=1)
    clf.fit(sc.fit_transform(X[i_tr]), y[i_tr])
    return i_val, predict_scores(clf, sc.transform(X[i_val]))[0]


def inner_select(df_tr, model, grid, inner_mode, feat_cols, seed):
    X = df_tr[feat_cols].to_numpy(dtype=np.float64)
    y = df_tr["label_queenless"].to_numpy(dtype=int)
    if inner_mode == "hive":
        g = df_tr["hive_id"].to_numpy()
        splits = list(GroupKFold(n_splits=len(np.unique(g))).split(X, y, g))
    else:
        g = df_tr["base_name"].to_numpy()
        splits = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed).split(X, y, g))
    tasks = [(pi, p, a, b) for pi, p in enumerate(grid) for a, b in splits]
    res = Parallel(n_jobs=-1, prefer="threads")(
        delayed(_fit_inner)(X, y, a, b, model, p, seed) for _, p, a, b in tasks)
    oof = {i: np.zeros(len(df_tr)) for i in range(len(grid))}
    msk = {i: np.zeros(len(df_tr), dtype=bool) for i in range(len(grid))}
    for (pi, _, _, _), (iv, pr) in zip(tasks, res):
        if pr is not None:
            oof[pi][iv] = pr
            msk[pi][iv] = True
    best, best_p, best_oof, best_msk = -1.0, grid[0], None, None
    for pi, p in enumerate(grid):
        if not msk[pi].any():
            continue
        s = f1_score(y[msk[pi]], (oof[pi][msk[pi]] >= 0.5).astype(int), pos_label=1, zero_division=0)
        if s > best:
            best, best_p, best_oof, best_msk = s, p, oof[pi].copy(), msk[pi].copy()
    best_dec, best_f1 = (3, 0.50), -1.0
    if best_oof is not None:
        for n in CANDIDATE_N:
            w = rolled(df_tr, best_oof, n)
            for th in CANDIDATE_THRESHOLDS:
                yt, yp, _ = decide(w, th, n)
                f = compute_metrics(yt, yp)["f1"]
                if f > best_f1:
                    best_f1, best_dec = f, (n, th)
    return best_p, best_dec, best_oof, best_msk


# ------------------------------------------------------------------- kat
def run_fold(df, scheme, model, fold, test_mask, inner_mode, grid, feat_cols, seed, sdir, say):
    stem = f"{scheme}__{model}__{fold}"
    meta_path = sdir / f"{stem}__meta.json"
    if meta_path.exists():
        say(f"  [{fold}] daha önce tamamlanmış, atlandı")
        return
    t0 = time.time()
    tr, te = df[~test_mask].reset_index(drop=True), df[test_mask].reset_index(drop=True)
    assert not (set(tr["base_name"]) & set(te["base_name"])), "Kayıt sızıntısı!"
    best_p, (bn, bth), oof, msk = inner_select(tr, model, grid, inner_mode, feat_cols, seed)

    sc = StandardScaler()
    Xtr = sc.fit_transform(tr[feat_cols].to_numpy(dtype=np.float64))
    ytr = tr["label_queenless"].to_numpy(dtype=int)
    Xte = sc.transform(te[feat_cols].to_numpy(dtype=np.float64))
    yte = te["label_queenless"].to_numpy(dtype=int)
    clf = build_estimator(model, best_p, seed=seed, n_jobs=-1).fit(Xtr, ytr)
    score, raw = predict_scores(clf, Xte)

    mw = compute_metrics(yte, (score >= 0.5).astype(int))
    yd, pd_, delay = decide(rolled(te, score, bn), bth, bn)
    md = compute_metrics(yd, pd_)

    mc = [c for c in META_COLS if c in df.columns]
    t = te[mc].copy(); t["score"] = score; t["raw"] = raw
    t.to_csv(sdir / f"{stem}__test.csv.gz", index=False, compression="gzip", float_format="%.6g")
    i = tr[mc].copy(); i["score"] = oof if oof is not None else np.nan
    i["valid"] = msk if msk is not None else False
    i.to_csv(sdir / f"{stem}__ic.csv.gz", index=False, compression="gzip", float_format="%.6g")

    row = {"sema": scheme, "model": model, "kat": fold, "en_iyi_parametreler": str(best_p),
           "secilen_N": bn, "secilen_esik": bth,
           "pencere_f1": mw["f1"], "pencere_precision": mw["precision"], "pencere_recall": mw["recall"],
           "pencere_fpr": mw["fpr"], "pencere_bal_acc": mw["balanced_acc"],
           "karar_f1": md["f1"], "karar_precision": md["precision"], "karar_recall": md["recall"],
           "karar_fpr": md["fpr"], "karar_bal_acc": md["balanced_acc"], "uyari_gecikmesi_sn": delay,
           "n_test_pencere": int(len(te)), "n_test_arisiz": int(yte.sum())}
    meta_path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")  # en son yazılır = kat tamam
    say(f"  [{fold}] ({time.time()-t0:.1f}s) Param={best_p} | Pencere F1={mw['f1']:.3f}, FPR={mw['fpr']:.3f} | "
        f"Karar (N={bn}, th={bth:.2f}) F1={md['f1']:.3f}, Prec={md['precision']:.3f}, "
        f"Rec={md['recall']:.3f}, FPR={md['fpr']:.3f}, Gecikme={delay:.1f}s")


def make_folds(df, scheme):
    if scheme == "LOHO":
        return [(f"kovan_{h}", (df["hive_id"] == h).to_numpy()) for h in sorted(df["hive_id"].unique())], "hive"
    if scheme == "LODO":
        return [(f"cihaz_{d}", (df["device"] == d).to_numpy()) for d in sorted(df["device"].unique())], "hive"
    if scheme == "BLOK":
        return [("egit_A_test_B", (df["blok"] == "B").to_numpy()),
                ("egit_B_test_A", (df["blok"] == "A").to_numpy())], "hive"
    if scheme == "H2":
        cols = sorted(c for c in df.columns if c.startswith("h2_r"))
        return [(c, (df[c] == "test").to_numpy()) for c in cols], "record"
    raise ValueError(f"Bilinmeyen şema: {scheme}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=r"cikti_adim2\ozellikler_mfcc.csv")
    ap.add_argument("--splits", default=r"cikti_adim2\bolme_kayit_tablosu.csv")
    ap.add_argument("--out", default="cikti_adim4")
    ap.add_argument("--schemes", default="LOHO,H2", help="LOHO,LODO,BLOK,H2 (virgülle)")
    ap.add_argument("--models", default="RF,SVM")
    ap.add_argument("--drop-c0", action="store_true")
    ap.add_argument("--exclude-rejected", action="store_true")
    ap.add_argument("--hizli", action="store_true", help="küçük alt küme + küçük ızgara (duman testi)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    parts = [n for n, on in (("c0siz", a.drop_c0), ("rejected_haric", a.exclude_rejected)) if on] or ["temel"]
    if a.hizli:
        parts.append("hizli")
    tag = a.tag or "_".join(parts)
    out = Path(a.out) / tag
    sdir = out / "skorlar"
    sdir.mkdir(parents=True, exist_ok=True)
    logf = (out / "kosu_raporu.txt").open("a", encoding="utf-8")

    def say(s=""):
        print(s, flush=True)
        logf.write(str(s) + "\n"); logf.flush()

    t_all = time.time()
    feat = pd.read_csv(a.features)
    spl = pd.read_csv(a.splits)
    keep = [c for c in spl.columns if c not in ("hive_id", "device", "label_queenless", "n_pencere")]
    df = feat.merge(spl[keep], on="base_name", how="inner")
    feat_cols = [c for c in ALL_FEATURES if not (a.drop_c0 and c.startswith("mfcc00_"))]
    for need in ("segment_idx", "window_idx", "recorded_at"):
        assert need in df.columns, f"'{need}' sütunu özellik tablosunda yok"

    say(f"=== Koşu etiketi: {tag} | şemalar: {a.schemes} | modeller: {a.models} ===")
    say(f"Özellik sayısı: {len(feat_cols)} ({'c0 çıkarıldı' if a.drop_c0 else 'c0 dahil'})")
    if a.exclude_rejected:
        assert "queen_status" in df.columns, "queen_status sütunu yok"
        n0, r0 = len(df), df["base_name"].nunique()
        df = df[df["queen_status"] != 2].reset_index(drop=True)
        say(f"Reddedilen ana arı (queen_status = 2) çıkarıldı: {n0-len(df)} pencere, {r0-df['base_name'].nunique()} kayıt")
        ct = df.drop_duplicates("base_name").groupby(["hive_id", "label_queenless"]).size().unstack(fill_value=0)
        say("Kalan kayıt sayısı (kovan x etiket):\n" + ct.to_string())
        if ct.shape[1] < 2 or (ct == 0).any().any():
            sys.exit("Bir kovanda bir sınıf kalmadı; bu koşu yapılamaz.")
    if a.hizli:
        rng = np.random.default_rng(0)
        ids = []
        for _, g in df.drop_duplicates("base_name").groupby(["hive_id", "label_queenless"]):
            arr = g["base_name"].to_numpy()
            ids += list(rng.choice(arr, size=min(len(arr), max(4, int(round(0.12 * len(arr))))), replace=False))
        df = df[df["base_name"].isin(ids)].reset_index(drop=True)
        say(f"[HIZLI] alt küme: {df['base_name'].nunique()} kayıt, {len(df)} pencere")
    say(f"Pencere: {len(df)} | ham kayıt: {df['base_name'].nunique()} | kovanlar: {sorted(df['hive_id'].unique().tolist())}")

    g = df.groupby("base_name")["segment_idx"].agg(["min", "max", "nunique"])
    gap = int((g["max"] - g["min"] + 1 != g["nunique"]).sum())
    say(f"Segment numarasında boşluk olan kayıt: {gap} / {len(g)} (0 ise pencere sırası tam kesintisiz)")

    grids = get_param_grids(a.hizli)
    (out / "config.json").write_text(json.dumps(
        {"etiket": tag, "ozellikler": feat_cols, "drop_c0": a.drop_c0, "exclude_rejected": a.exclude_rejected,
         "hizli": a.hizli, "seed": a.seed, "n_pencere": int(len(df)), "n_kayit": int(df["base_name"].nunique()),
         "adaylar_N": CANDIDATE_N, "adaylar_esik": CANDIDATE_THRESHOLDS,
         "siralama_duzeltmesi": "kayit -> segment_idx -> window_idx"}, ensure_ascii=False, indent=2), encoding="utf-8")

    for scheme in [s.strip() for s in a.schemes.split(",")]:
        folds, inner_mode = make_folds(df, scheme)
        for model in [m.strip() for m in a.models.split(",")]:
            say(f"\n--- Şema: {scheme} | Model: {model} ---")
            for fold, mask in folds:
                run_fold(df, scheme, model, fold, mask, inner_mode, grids[model], feat_cols, a.seed, sdir, say)

    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(sdir.glob("*__meta.json"))]
    res = pd.DataFrame(rows)
    res.to_csv(out / "kat_sonuclari.csv", index=False, encoding="utf-8-sig")
    say("\n=== ÖZET (katlar arası ortalama) ===")
    cols = ["pencere_f1", "pencere_fpr", "karar_f1", "karar_fpr", "karar_recall", "karar_bal_acc"]
    say(res.groupby(["sema", "model"])[cols].mean().round(4).to_string())
    say(f"\nToplam süre: {(time.time()-t_all)/60:.1f} dk | Kaydedildi -> {out.resolve()}")
    logf.close()


if __name__ == "__main__":
    main()