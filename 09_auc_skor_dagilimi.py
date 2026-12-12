#!/usr/bin/env python3
"""
09 - ANALİZ 1: ROC-AUC, PR-AUC ve skor dağılımları
Girdi : cikti_adim4/<koşu>/skorlar/*__test.csv.gz   (08 numaralı betiğin kaydettiği test skorları)
Çıktı : cikti_adim4/<koşu>/analiz1/ -> auc_tablosu.csv, auc_raporu.txt,
        skor_dagilimi_LOHO.png, skor_dagilimi_H2.png

Ne ölçüyoruz?
  ROC-AUC : Rastgele seçilen bir ana arısız örneğin skorunun, rastgele seçilen bir ana arılı örneğin
            skorundan yüksek çıkma olasılığı. 0,50 = yazı-tura; 1,00 = mükemmel ayırma; <0,50 = tersine.
  PR-AUC  : Ana arısız sınıfı yakalama kalitesi (precision-recall eğrisi altındaki alan). "Şans" düzeyi
            ana arısız payına eşittir (kovan 1'de ~%11, kovan 5'te ~%26). Bunun üstü anlamlıdır.
Her ikisi de eşikten bağımsızdır: modelin iki sınıfı GENEL olarak ayırıp ayıramadığını gösterir.
İki birim raporlanır: PENCERE (10 sn) ve KAYIT (aynı kayıttaki pencere skorlarının ortalaması).
Güven aralığı yalnızca kayıt düzeyinde, kayıtların yeniden örneklenmesiyle (bootstrap) hesaplanır,
çünkü aynı kaydın pencereleri birbirine bağımlıdır.

Kullanım:
    python -m pip install matplotlib
    python 09_auc_skor_dagilimi.py
    python 09_auc_skor_dagilimi.py --dir cikti_adim4\\temel
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HIVES = [1, 3, 4, 5]


def safe_aucs(y, s):
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))


def rec_level(df):
    g = df.groupby("base_name").agg(y=("label_queenless", "first"), s=("score", "mean"))
    return g["y"].to_numpy(), g["s"].to_numpy()


def boot_ci(y, s, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    r, p = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        r.append(roc_auc_score(y[i], s[i]))
        p.append(average_precision_score(y[i], s[i]))
    return np.percentile(r, [2.5, 97.5]), np.percentile(p, [2.5, 97.5])


def load_scores(d):
    data = {}
    for p in sorted((d / "skorlar").glob("*__test.csv.gz")):
        scheme, model, fold = p.name.replace("__test.csv.gz", "").split("__")
        data.setdefault((scheme, model), {})[fold] = pd.read_csv(p)
    return data


def build_rows(data):
    rows = []
    for model in ("RF", "SVM"):
        for fold, df in sorted(data.get(("LOHO", model), {}).items()):
            h = int(df["hive_id"].iloc[0])
            y, s = df["label_queenless"].to_numpy(), df["score"].to_numpy()
            rw, pw = safe_aucs(y, s)
            yr, sr = rec_level(df)
            rr, pr = safe_aucs(yr, sr)
            rci, pci = boot_ci(yr, sr)
            rows.append(dict(sema="LOHO", model=model, kovan=h, n_pencere=len(df), n_kayit=len(yr),
                             arisiz_pay_pencere=y.mean(), arisiz_pay_kayit=yr.mean(),
                             roc_auc_pencere=rw, pr_auc_pencere=pw,
                             roc_auc_kayit=rr, roc_kayit_ga_alt=rci[0], roc_kayit_ga_ust=rci[1],
                             pr_auc_kayit=pr, pr_kayit_ga_alt=pci[0], pr_kayit_ga_ust=pci[1]))
        folds = data.get(("H2", model), {})
        for h in HIVES:
            vals = {k: [] for k in ("rw", "pw", "rr", "pr")}
            prev_w, prev_r = [], []
            for fold, df in sorted(folds.items()):
                d = df[df["hive_id"] == h]
                if d.empty:
                    continue
                y, s = d["label_queenless"].to_numpy(), d["score"].to_numpy()
                rw, pw = safe_aucs(y, s)
                yr, sr = rec_level(d)
                rr, pr = safe_aucs(yr, sr)
                for k, v in zip(("rw", "pw", "rr", "pr"), (rw, pw, rr, pr)):
                    vals[k].append(v)
                prev_w.append(y.mean()); prev_r.append(yr.mean())
            if not vals["rw"]:
                continue
            m = {k: float(np.nanmean(v)) for k, v in vals.items()}
            sd = {k: float(np.nanstd(v, ddof=1)) if np.sum(~np.isnan(v)) > 1 else np.nan for k, v in vals.items()}
            rows.append(dict(sema="H2", model=model, kovan=h, n_pencere=np.nan, n_kayit=np.nan,
                             arisiz_pay_pencere=float(np.mean(prev_w)), arisiz_pay_kayit=float(np.mean(prev_r)),
                             roc_auc_pencere=m["rw"], pr_auc_pencere=m["pw"],
                             roc_auc_kayit=m["rr"], pr_auc_kayit=m["pr"],
                             roc_auc_pencere_std=sd["rw"], pr_auc_pencere_std=sd["pw"],
                             roc_auc_kayit_std=sd["rr"], pr_auc_kayit_std=sd["pr"]))
    return pd.DataFrame(rows)


def dist_figure(data, res, scheme, path):
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.5))
    for i, model in enumerate(("RF", "SVM")):
        col = "score" if model == "RF" else "raw"
        folds = data.get((scheme, model), {})
        if not folds:
            continue
        allx = pd.concat(folds.values())
        for j, h in enumerate(HIVES):
            ax = axes[i, j]
            d = allx[allx["hive_id"] == h]
            if d.empty:
                ax.axis("off"); continue
            lo, hi = d[col].quantile(0.01), d[col].quantile(0.99)
            bins = np.linspace(lo, hi, 40)
            for lab, name in ((0, "ana arılı"), (1, "ana arısız")):
                v = d.loc[d["label_queenless"] == lab, col].clip(lo, hi)
                if len(v):
                    ax.hist(v, bins=bins, density=True, alpha=0.55, label=f"{name} (n={len(v):,})".replace(",", "."))
            a = res[(res["sema"] == scheme) & (res["model"] == model) & (res["kovan"] == h)]
            auc = a["roc_auc_pencere"].iloc[0] if len(a) else np.nan
            ax.set_title(f"{model} | kovan {h} | ROC-AUC = {auc:.2f}", fontsize=10)
            ax.set_xlabel("RF olasılığı" if model == "RF" else "SVM karar değeri (0 = karar sınırı)", fontsize=9)
            if model == "SVM":
                ax.axvline(0, color="k", lw=0.8, ls="--")
            ax.legend(fontsize=8)
            ax.set_yticks([])
    kind = "eğitimde görülmeyen kovan (LOHO)" if scheme == "LOHO" else "aynı kovandan rastgele test (H2)"
    fig.suptitle(f"Model skorlarının sınıflara göre dağılımı - {kind}", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=r"cikti_adim4\temel")
    a = ap.parse_args()
    d = Path(a.dir)
    out = d / "analiz1"
    out.mkdir(parents=True, exist_ok=True)
    log = []

    def say(s=""):
        print(s)
        log.append(str(s))

    data = load_scores(d)
    say(f"Okunan skor dosyaları: {sum(len(v) for v in data.values())} kat | şema/model: {sorted(data)}")
    res = build_rows(data)
    res.to_csv(out / "auc_tablosu.csv", index=False, encoding="utf-8-sig")

    def f(x, nd=2):
        return "  -  " if pd.isna(x) else f"{x:.{nd}f}"

    for scheme, title in (("LOHO", "EĞİTİMDE GÖRÜLMEYEN KOVAN (LOHO)"), ("H2", "AYNI KOVANDAN RASTGELE TEST (H2, 5 tekrarın ort ± std)")):
        say(f"\n=== {title} ===")
        say("Kovan | Model | Ana arısız payı (pencere) | ROC-AUC pencere | ROC-AUC kayıt [%95 GA] | PR-AUC pencere (şans) | PR-AUC kayıt (şans)")
        for _, r in res[res["sema"] == scheme].sort_values(["kovan", "model"]).iterrows():
            if scheme == "LOHO":
                ra = f"{f(r.roc_auc_kayit)} [{f(r.roc_kayit_ga_alt)}-{f(r.roc_kayit_ga_ust)}]"
                pa = f"{f(r.pr_auc_kayit)} ({f(r.arisiz_pay_kayit)})"
                rw = f(r.roc_auc_pencere)
            else:
                ra = f"{f(r.roc_auc_kayit)} ± {f(r.roc_auc_kayit_std)}"
                pa = f"{f(r.pr_auc_kayit)} ({f(r.arisiz_pay_kayit)})"
                rw = f"{f(r.roc_auc_pencere)} ± {f(r.roc_auc_pencere_std)}"
            say(f"  {int(r.kovan):>3} | {r.model:<3} | {f(r.arisiz_pay_pencere)} | {rw} | {ra} | "
                f"{f(r.pr_auc_pencere)} ({f(r.arisiz_pay_pencere)}) | {pa}")

    for scheme in ("LOHO", "H2"):
        if any(k[0] == scheme for k in data):
            dist_figure(data, res, scheme, out / f"skor_dagilimi_{scheme}.png")
    say("\nOKUMA REHBERİ: ROC-AUC ~0,50 -> model iki sınıfı ayıramıyor; <0,50 -> sıralamayı tersine yapıyor.")
    say("PR-AUC'yi parantez içindeki şans düzeyiyle (ana arısız payı) karşılaştırın.")
    say(f"Kaydedildi -> {out.resolve()}")
    (out / "auc_raporu.txt").write_text("\n".join(log), encoding="utf-8")


if __name__ == "__main__":
    main()