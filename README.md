# Acoustic Beehive Monitoring: Hive-Independent Generalization & Identity Encoding Analysis

Modular Python pipeline developed for **BM331 Computer Engineering Design Study I** at Bilecik Şeyh Edebali University. This repository evaluates hive-independent generalization and feature-level identity encoding in queen bee presence/absence detection using **Mel-Frequency Cepstral Coefficients (MFCC)** with **Random Forest (RF)** and **Support Vector Machine (SVM)** classifiers on the *Smart Bee Colony Monitor* dataset.

## Pipeline Scripts

1. `01_kesfet_beehive_kaggle.py` – Initial metadata and audio directory inspection.
2. `02_etiket_ve_eslesme.py` – Binary label verification (`queen_presence`) and filename matching.
3. `03_segment_eslesme.py` – Mapping raw recording IDs to 60-second `__segmentN.wav` files.
4. `04_envanter_segment_bazli.py` – Recording/segment inventory and audio header verification (1,222 recordings, 7,100 segments).
5. `05_mfcc_cikar.py` – Resampling to 16 kHz, 10 s non-overlapping windowing (42,600 windows), and 26-dimensional MFCC extraction.
6. `06_bolmeler_olustur.py` – Leakage-free record-grouped splits (**LOHO**, **LODO**, **BLOK**, and **H2**).
7. `07_model_egitim_degerlendirme.py` – Nested cross-validation, hyperparameter tuning, and sequential decision aggregation.
8. `08_model_egitim_skor_kaydi.py` – Out-of-fold/test score logging, time-ordered sequential aggregation, and $c_0$ ablation runs.
9. `09_auc_skor_dagilimi.py` – Window/record ROC-AUC, PR-AUC, bootstrap confidence intervals, and score distribution plots.
10. `10_kimlik_testi.py` – Hive/device identity encoding and cross-hive similarity analysis.

## Setup

```bash
pip install -r requirements.txt