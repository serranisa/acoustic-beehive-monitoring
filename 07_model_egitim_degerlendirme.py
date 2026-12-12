#!/usr/bin/env python3
"""
ADIM 3 - Random Forest (RF) ve Support Vector Machine (SVM) Eğitimi ve Kovan Bazlı Değerlendirme
(Windows / Python 3.14 uyumlu iş parçacığı paralelliği + LinearSVC + iterasyon kontrollü sürüm)
"""
import argparse
import itertools
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

warnings.filterwarnings("ignore", category=ConvergenceWarning)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

FEATURE_COLS = [f"mfcc{k:02d}_{s}" for s in ("mean", "std") for k in range(13)]
WIN_SECONDS = 10.0
CANDIDATE_N = [1, 3, 5, 6]
CANDIDATE_THRESHOLDS = [0.35, 0.45, 0.50, 0.55, 0.65]


def sigmoid(x):
    """Taşma (overflow) korumalı [0, 1] sigmoid dönüşümü."""
    x_clip = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def get_param_grids():
    """ESP32 bellek ve işlem sınırlarıyla uyumlu hiperparametre adayları."""
    rf_grid = [
        {"n_estimators": n, "max_depth": d, "min_samples_leaf": leaf}
        for n, d, leaf in itertools.product(
            [50, 100],
            [6, 10, 14],
            [2, 5],
        )
    ]
    svm_grid = [
        {"kernel": "linear", "C": 0.5},
        {"kernel": "linear", "C": 1.0},
        {"kernel": "rbf", "C": 1.0, "gamma": "scale"},
        {"kernel": "rbf", "C": 2.0, "gamma": "scale"},
        {"kernel": "rbf", "C": 1.0, "gamma": 0.05},
    ]
    return {"RF": rf_grid, "SVM": svm_grid}


def build_estimator(model_name, params, seed=42, n_jobs=-1):
    if model_name == "RF":
        return RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            class_weight="balanced",
            random_state=seed,
            n_jobs=n_jobs,
        )
    if model_name == "SVM":
        if params["kernel"] == "linear":
            return LinearSVC(
                C=params["C"],
                class_weight="balanced",
                dual="auto",
                max_iter=5000,
                random_state=seed,
            )
        return SVC(
            kernel="rbf",
            C=params["C"],
            gamma=params["gamma"],
            class_weight="balanced",
            cache_size=2000,
            max_iter=15000,
            random_state=seed,
        )
    raise ValueError(f"Bilinmeyen model: {model_name}")


def predict_positive_score(clf, X):
    """RF için sınıf olasılığı, SVM için karar sınırını (0 -> 0.50) koruyan sigmoid skoru döndürür."""
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    return sigmoid(clf.decision_function(X))


def compute_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "fpr": fpr,
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n_pos": int(tp + fn),
        "n_neg": int(tn + fp),
    }


def apply_consecutive_decision(df_sub, probs, n_win, threshold):
    work = df_sub[["hive_id", "base_name", "recorded_at", "window_idx", "label_queenless"]].copy()
    work["prob"] = probs
    work = work.sort_values(["hive_id", "recorded_at", "base_name", "window_idx"]).reset_index(drop=True)

    roll_prob = (
        work.groupby("base_name", sort=False)["prob"]
        .transform(lambda s: s.rolling(window=n_win, min_periods=1).mean())
    )
    work["pred"] = (roll_prob >= threshold).astype(int)

    delays = []
    for _, grp in work[work["label_queenless"] == 1].groupby("base_name", sort=False):
        pos_hits = np.where(grp["pred"].to_numpy() == 1)[0]
        if len(pos_hits) > 0:
            delays.append((int(pos_hits[0]) + 1) * WIN_SECONDS)
    mean_delay_s = float(np.mean(delays)) if delays else float(n_win * WIN_SECONDS)
    return work["label_queenless"].to_numpy(), work["pred"].to_numpy(), mean_delay_s


def bootstrap_ci(values, n_boot=2000, seed=42):
    arr = np.asarray(values, dtype=float)
    if len(arr) <= 1:
        val = float(arr[0]) if len(arr) == 1 else np.nan
        return val, val
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _fit_inner_split(X_tr, y_tr, idx_in_tr, idx_in_val, model_name, params, seed):
    if len(np.unique(y_tr[idx_in_tr])) < 2:
        return idx_in_val, None
    scaler = StandardScaler()
    X_in_tr = scaler.fit_transform(X_tr[idx_in_tr])
    X_in_val = scaler.transform(X_tr[idx_in_val])
    clf = build_estimator(model_name, params, seed=seed, n_jobs=1)
    clf.fit(X_in_tr, y_tr[idx_in_tr])
    return idx_in_val, predict_positive_score(clf, X_in_val)


def inner_select_hyperparams(df_tr, model_name, grid, inner_mode, seed=42):
    X_tr = df_tr[FEATURE_COLS].to_numpy(dtype=np.float64)
    y_tr = df_tr["label_queenless"].to_numpy(dtype=int)

    if inner_mode == "hive":
        groups = df_tr["hive_id"].to_numpy()
        n_groups = len(np.unique(groups))
        splitter = GroupKFold(n_splits=n_groups)
        splits = list(splitter.split(X_tr, y_tr, groups))
    else:
        groups = df_tr["base_name"].to_numpy()
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
        splits = list(splitter.split(X_tr, y_tr, groups))

    tasks = [
        (p_idx, params, idx_in_tr, idx_in_val)
        for p_idx, params in enumerate(grid)
        for idx_in_tr, idx_in_val in splits
    ]

    results = Parallel(n_jobs=-1, prefer="threads")(
        delayed(_fit_inner_split)(X_tr, y_tr, idx_in_tr, idx_in_val, model_name, params, seed)
        for _, params, idx_in_tr, idx_in_val in tasks
    )

    oof_by_param = {i: np.zeros(len(df_tr), dtype=float) for i in range(len(grid))}
    mask_by_param = {i: np.zeros(len(df_tr), dtype=bool) for i in range(len(grid))}

    for (p_idx, _, _, _), (idx_val, probs) in zip(tasks, results):
        if probs is not None:
            oof_by_param[p_idx][idx_val] = probs
            mask_by_param[p_idx][idx_val] = True

    best_score = -1.0
    best_params = grid[0]
    best_oof_probs = None

    for p_idx, params in enumerate(grid):
        vmask = mask_by_param[p_idx]
        if not np.any(vmask):
            continue
        score = f1_score(
            y_tr[vmask],
            (oof_by_param[p_idx][vmask] >= 0.5).astype(int),
            pos_label=1,
            zero_division=0,
        )
        if score > best_score:
            best_score = score
            best_params = params
            best_oof_probs = oof_by_param[p_idx].copy()

    best_decision = (3, 0.50)
    best_dec_f1 = -1.0
    if best_oof_probs is not None:
        for n_win in CANDIDATE_N:
            for th in CANDIDATE_THRESHOLDS:
                yt, yp, _ = apply_consecutive_decision(df_tr, best_oof_probs, n_win, th)
                m = compute_metrics(yt, yp)
                if m["f1"] > best_dec_f1:
                    best_dec_f1 = m["f1"]
                    best_decision = (n_win, th)

    return best_params, best_decision


def evaluate_scheme(df_all, scheme_name, folds, inner_mode, grids, log_fn, seed=42):
    fold_rows = []
    fusion_rows = []

    for model_name in ["RF", "SVM"]:
        t_m = time.time()
        log_fn(f"\n--- Şema: {scheme_name} | Model: {model_name} ---")

        for fold_name, test_mask in folds:
            t_f = time.time()
            df_tr = df_all[~test_mask].reset_index(drop=True)
            df_te = df_all[test_mask].reset_index(drop=True)

            assert len(set(df_tr["base_name"]) & set(df_te["base_name"])) == 0, "Kayıt sızıntısı tespit edildi!"

            best_params, (best_n, best_th) = inner_select_hyperparams(
                df_tr, model_name, grids[model_name], inner_mode=inner_mode, seed=seed
            )

            scaler = StandardScaler()
            X_tr = scaler.fit_transform(df_tr[FEATURE_COLS].to_numpy(dtype=np.float64))
            y_tr = df_tr["label_queenless"].to_numpy(dtype=int)
            X_te = scaler.transform(df_te[FEATURE_COLS].to_numpy(dtype=np.float64))
            y_te = df_te["label_queenless"].to_numpy(dtype=int)

            clf = build_estimator(model_name, best_params, seed=seed, n_jobs=-1)
            clf.fit(X_tr, y_tr)
            te_probs = predict_positive_score(clf, X_te)

            y_pred_win = (te_probs >= 0.50).astype(int)
            m_win = compute_metrics(y_te, y_pred_win)

            yt_dec, yp_dec, delay_s = apply_consecutive_decision(df_te, te_probs, best_n, best_th)
            m_dec = compute_metrics(yt_dec, yp_dec)

            row = {
                "sema": scheme_name,
                "model": model_name,
                "kat": fold_name,
                "en_iyi_parametreler": str(best_params),
                "secilen_N": best_n,
                "secilen_esik": best_th,
                "pencere_f1": m_win["f1"],
                "pencere_precision": m_win["precision"],
                "pencere_recall": m_win["recall"],
                "pencere_fpr": m_win["fpr"],
                "pencere_bal_acc": m_win["balanced_acc"],
                "karar_f1": m_dec["f1"],
                "karar_precision": m_dec["precision"],
                "karar_recall": m_dec["recall"],
                "karar_fpr": m_dec["fpr"],
                "karar_bal_acc": m_dec["balanced_acc"],
                "uyari_gecikmesi_sn": delay_s,
                "tn": m_dec["tn"],
                "fp": m_dec["fp"],
                "fn": m_dec["fn"],
                "tp": m_dec["tp"],
            }
            fold_rows.append(row)

            for n_fixed in [1, 3, 6]:
                yt_n, yp_n, d_n = apply_consecutive_decision(df_te, te_probs, n_fixed, 0.50)
                mn = compute_metrics(yt_n, yp_n)
                fusion_rows.append({
                    "sema": scheme_name,
                    "model": model_name,
                    "kat": fold_name,
                    "N_pencere": n_fixed,
                    "pencere_suresi_sn": n_fixed * WIN_SECONDS,
                    "f1": mn["f1"],
                    "precision": mn["precision"],
                    "recall": mn["recall"],
                    "fpr": mn["fpr"],
                    "uyari_gecikmesi_sn": d_n,
                })

            log_fn(
                f"  [{fold_name}] ({time.time() - t_f:.1f}s) Param={best_params} | "
                f"Pencere F1={m_win['f1']:.3f}, FPR={m_win['fpr']:.3f} | "
                f"Karar (N={best_n}, th={best_th:.2f}) F1={m_dec['f1']:.3f}, "
                f"Prec={m_dec['precision']:.3f}, Rec={m_dec['recall']:.3f}, "
                f"FPR={m_dec['fpr']:.3f}, Gecikme={delay_s:.1f}s"
            )

        log_fn(f"  -> {model_name} tamamlandı ({time.time() - t_m:.1f} sn)")

    return pd.DataFrame(fold_rows), pd.DataFrame(fusion_rows)


def summarize_results(df_folds):
    summary = []
    for (sema, model), g in df_folds.groupby(["sema", "model"], sort=False):
        for level, prefix in [("Pencere (10 sn)", "pencere_"), ("Ardışık Karar", "karar_")]:
            f1_lo, f1_hi = bootstrap_ci(g[prefix + "f1"])
            fpr_lo, fpr_hi = bootstrap_ci(g[prefix + "fpr"])
            summary.append({
                "sema": sema,
                "model": model,
                "duzey": level,
                "f1_ort": g[prefix + "f1"].mean(),
                "f1_std": g[prefix + "f1"].std(ddof=1) if len(g) > 1 else 0.0,
                "f1_ci95_alt": f1_lo,
                "f1_ci95_ust": f1_hi,
                "precision_ort": g[prefix + "precision"].mean(),
                "recall_ort": g[prefix + "recall"].mean(),
                "fpr_ort": g[prefix + "fpr"].mean(),
                "fpr_std": g[prefix + "fpr"].std(ddof=1) if len(g) > 1 else 0.0,
                "fpr_ci95_alt": fpr_lo,
                "fpr_ci95_ust": fpr_hi,
                "bal_acc_ort": g[prefix + "bal_acc"].mean(),
                "gecikme_ort_sn": g["uyari_gecikmesi_sn"].mean() if prefix == "karar_" else WIN_SECONDS,
            })
    return pd.DataFrame(summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=r"cikti_adim2\ozellikler_mfcc.csv")
    ap.add_argument("--splits", default=r"cikti_adim2\bolme_kayit_tablosu.csv")
    ap.add_argument("--out", default="cikti_adim3")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "modeller").mkdir(exist_ok=True)
    log = []

    def say(s=""):
        print(s, flush=True)
        log.append(str(s))

    t0 = time.time()
    df_feat = pd.read_csv(a.features)
    df_spl = pd.read_csv(a.splits)
    split_cols = [c for c in df_spl.columns if c not in ("hive_id", "device", "label_queenless", "n_pencere")]
    df = df_feat.merge(df_spl[split_cols], on="base_name", how="inner")

    say(f"Toplam yüklenen pencere: {len(df)} | Ham kayıt: {df['base_name'].nunique()} | Özellik sayısı: {len(FEATURE_COLS)}")
    grids = get_param_grids()

    all_folds = []
    all_fusions = []

    # 1) LOHO
    loho_folds = [(f"kovan_{h}", (df["hive_id"] == h).to_numpy()) for h in sorted(df["hive_id"].unique())]
    f_loho, fu_loho = evaluate_scheme(df, "LOHO", loho_folds, "hive", grids, say, seed=a.seed)
    all_folds.append(f_loho)
    all_fusions.append(fu_loho)

    # 2) LODO
    if "device" in df.columns:
        lodo_folds = [(f"cihaz_{d}", (df["device"] == d).to_numpy()) for d in sorted(df["device"].unique())]
        f_lodo, fu_lodo = evaluate_scheme(df, "LODO", lodo_folds, "hive", grids, say, seed=a.seed)
        all_folds.append(f_lodo)
        all_fusions.append(fu_lodo)

    # 3) BLOK
    blok_folds = [
        ("egit_A_test_B", (df["blok"] == "B").to_numpy()),
        ("egit_B_test_A", (df["blok"] == "A").to_numpy()),
    ]
    f_blok, fu_blok = evaluate_scheme(df, "BLOK", blok_folds, "hive", grids, say, seed=a.seed)
    all_folds.append(f_blok)
    all_fusions.append(fu_blok)

    # 4) H2
    h2_cols = sorted([c for c in df.columns if c.startswith("h2_r")])
    h2_folds = [(c, (df[c] == "test").to_numpy()) for c in h2_cols]
    f_h2, fu_h2 = evaluate_scheme(df, "H2", h2_folds, "record", grids, say, seed=a.seed)
    all_folds.append(f_h2)
    all_fusions.append(fu_h2)

    df_folds = pd.concat(all_folds, ignore_index=True)
    df_fusions = pd.concat(all_fusions, ignore_index=True)
    df_summary = summarize_results(df_folds)

    say("\n=====================================================================")
    say("GENEL ÖZET TABLOSU (Ortalama, Std ve %95 Bootstrap Güven Aralığı)")
    say("=====================================================================")
    say(df_summary.round(4).to_string(index=False))

    # H1 Hipotez Kontrolü
    say("\n=== H1 İSTATİSTİKSEL KARŞILAŞTIRMA (LOHO Eşleştirilmiş Wilcoxon Testi) ===")
    rf_loho = df_folds[(df_folds["sema"] == "LOHO") & (df_folds["model"] == "RF")].sort_values("kat")
    svm_loho = df_folds[(df_folds["sema"] == "LOHO") & (df_folds["model"] == "SVM")].sort_values("kat")
    for metric in ["pencere_f1", "karar_f1", "pencere_fpr", "karar_fpr"]:
        diff = rf_loho[metric].to_numpy() - svm_loho[metric].to_numpy()
        if np.allclose(diff, 0):
            stat, pval = 0.0, 1.0
        else:
            stat, pval = wilcoxon(rf_loho[metric].to_numpy(), svm_loho[metric].to_numpy())
        say(f"  {metric}: RF_ort={rf_loho[metric].mean():.4f} vs SVM_ort={svm_loho[metric].mean():.4f} | W={stat:.3f}, p={pval:.4f}")
    say("  NOT: Test edilen kovan sayısı n=4 olduğu için p-değerleri betimleyici bulgu olarak yorumlanmalıdır.")

    # H2 Hipotez Kontrolü
    say("\n=== H2 GENELLENEBİLİRLİK KARŞILAŞTIRMASI (LOHO vs H2) ===")
    for model_name in ["RF", "SVM"]:
        loho_f1 = df_folds[(df_folds["sema"] == "LOHO") & (df_folds["model"] == model_name)]["karar_f1"].mean()
        h2_f1 = df_folds[(df_folds["sema"] == "H2") & (df_folds["model"] == model_name)]["karar_f1"].mean()
        say(f"  {model_name}: H2 (Aynı Kovan Rastgele) Karar F1={h2_f1:.4f} -> LOHO (Yeni Kovan) Karar F1={loho_f1:.4f} (Fark={h2_f1 - loho_f1:+.4f})")

    # ESP32 C/C++ aktarımı için tüm veriyle nihai modelleri eğit ve kaydet
    say("\n=== ESP32 AKTARIMI İÇİN NİHAİ MODELLERİN KAYDEDİLMESİ ===")
    for model_name in ["RF", "SVM"]:
        best_p, best_dec = inner_select_hyperparams(df, model_name, grids[model_name], inner_mode="hive", seed=a.seed)
        scaler_full = StandardScaler()
        X_full = scaler_full.fit_transform(df[FEATURE_COLS].to_numpy(dtype=np.float64))
        y_full = df["label_queenless"].to_numpy(dtype=int)
        clf_full = build_estimator(model_name, best_p, seed=a.seed, n_jobs=-1)
        clf_full.fit(X_full, y_full)
        artifact = {
            "model_name": model_name,
            "best_params": best_p,
            "best_decision_N_th": best_dec,
            "feature_cols": FEATURE_COLS,
            "scaler": scaler_full,
            "classifier": clf_full,
        }
        save_path = out / "modeller" / f"{model_name.lower()}_esp32_hazir.joblib"
        joblib.dump(artifact, save_path)
        say(f"  {model_name} kaydedildi -> {save_path} | Parametreler: {best_p} | Karar (N, eşik): {best_dec}")

    df_folds.to_csv(out / "kat_bazli_sonuclar.csv", index=False, encoding="utf-8-sig")
    df_summary.to_csv(out / "model_karsilastirma_ozet.csv", index=False, encoding="utf-8-sig")
    df_fusions.to_csv(out / "karar_birlesimi_karsilastirma.csv", index=False, encoding="utf-8-sig")
    say(f"\nToplam süre: {(time.time() - t0)/60:.1f} dk | Tüm çıktılar kaydedildi -> {out.resolve()}")
    (out / "model_raporu.txt").write_text("\n".join(log), encoding="utf-8")


if __name__ == "__main__":
    main()