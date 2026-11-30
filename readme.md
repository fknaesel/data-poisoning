# Mitigating Data Poisoning in EV Charging Behavior Modeling via Unsupervised Anomaly Detection

This repository contains the reproducible Python pipeline, experimental scripts, and manuscript for the study **"Mitigating Data Poisoning in EV Charging Behavior Modeling via Unsupervised Anomaly Detection"** by **Frank J. Knaesel** (IFSC) and **Janine Kniess** (UDESC – PPGCAP).

## Overview

The growing adoption of Electric Vehicles (EVs) generates large volumes of heterogeneous, Non-IID charging telemetry used for behavioral modeling. However, these pipelines are vulnerable to **data poisoning attacks**, where compromised nodes inject physically inconsistent records to corrupt downstream machine learning models.

This project implements and benchmarks a lightweight, label-free unsupervised anomaly detection pipeline over **8,354 real-world EV charging sessions** (across 20 charging stations), comparing four model configurations across two operational threat regimes and 30 poisoning rates ($\alpha \in [1\%, 30\%]$):

* **Isolation Forest (`Auto`)**: Unscaled features, `n_estimators=100`, `contamination='auto'` (fixed threshold `offset_ = -0.5`).
* **Isolation Forest (`Cont`)**: Unscaled features, explicit contamination threshold calibrated to $\alpha$.
* **Local Outlier Factor (`LOF`)**: Standardized features (`StandardScaler`), `n_neighbors=20` (transductive `fit_predict` in Scenario B; inductive `novelty=True` in Scenario A).
* **DBSCAN-Kneedle**: Standardized features (`StandardScaler`), `min_samples=10`, with deterministic $\epsilon$ selection via the Kneedle algorithm on the sorted $k$-NN distance curve and inductive evaluation via Euclidean distance to clean core samples (`components_`).

> **Note on Feature Scaling:** Replacing `StandardScaler` with `RobustScaler` (median and IQR) was also evaluated across all 30 poisoning rates and discarded because it negatively affects overall results—failing to prevent Scenario B collapse once tampered records form dense regions, while degrading clean-baseline detection in Scenario A (reducing mean F1 from `0.961` to `0.911` for `DBSCAN-Kneedle` and to `0.900` for `LOF`).

---

## Threat Model & Experimental Scenarios

All experiments use a fixed random seed (`77`) and four continuous behavioral attributes (`initial_soc`, `final_soc`, `charging_duration`, `energy_consumed_kWh`). Tampered records are generated deterministically by scaling `charging_duration` by $10\times$ and setting `initial_soc` to `0.0`.

| Scenario | Regime | Description | Target Set Size | Poisoned Sessions ($\alpha = 1\% \text{--} 30\%$) |
| :--- | :--- | :--- | :---: | :---: |
| **Scenario B** | Transductive | Poisoning injected **before training** directly into the full dataset. | $8,354$ | $83 \text{--} 2,506$ |
| **Scenario A** | Inductive | Poisoning injected **after clean training** using a leakage-free 80/20 split ($6,683$ clean train / $1,671$ held-out test). | $1,671$ | $16 \text{--} 501$ |

---

## Key Results Summary

Mean F1-Score, False Positive Rate (`FPR`), False Negative Rate (`FNR`), and per-evaluation execution time across all 30 poisoning rates ($\alpha = 1\%$ to $30\%$):

| Algorithm | Scenario | F1 ($\alpha=1\%$) | F1 ($\alpha=5\%$) | F1 ($\alpha=15\%$) | F1 ($\alpha=30\%$) | **Mean F1** | **Mean FPR** | **Mean FNR** | **Mean Time (s)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IF Auto** | B | 0.113 | 0.458 | 0.585 | 0.434 | 0.501 | 0.1223 | 0.3068 | 0.236 |
| **IF Cont** | B | 0.431 | 0.640 | 0.583 | 0.486 | **0.559** | 0.0902 | 0.4405 | 0.305 |
| **LOF** | B | 0.262 | 0.114 | 0.040 | 0.057 | 0.084 | 0.0099 | 0.9394 | 0.084 |
| **DBSCAN-Kneedle** | B | 0.323 | 0.062 | 0.057 | 0.016 | 0.069 | 0.0051 | 0.9598 | 0.536 |
| **IF Auto** | A | 0.084 | 0.333 | 0.623 | 0.798 | 0.574 | 0.2110 | 0.0000 | 0.162 |
| **IF Cont** | A | 0.121 | 0.623 | 0.826 | 0.878 | 0.772 | 0.0302 | 0.2262 | 0.165 |
| **LOF** | A | 0.542 | 0.860 | 0.954 | 0.979 | 0.918 | 0.0165 | 0.0040 | **0.073** |
| **DBSCAN-Kneedle** | A | 0.727 | 0.933 | 0.977 | 0.988 | **0.961** | **0.0074** | **0.0000** | 0.226 |

**Main Takeaways:**
* **Clean Baseline (Scenario A — Recommended):** `DBSCAN-Kneedle` achieves the highest accuracy (mean F1 = **0.961**, **0 FN / 0.0000 FNR** across all rates, and only 7–12 false positives on clean test data, mean FPR = **0.0074**). `LOF (novelty=True)` is the best edge/low-latency alternative (mean F1 = **0.918**, mean FPR = **0.0165**, mean FNR = **0.0040**, **0.073 s** per step). `IF Auto` achieves `0.0000` FNR but suffers ~21% false positives (`249–349` FP).
* **Contaminated Training (Scenario B — Unviable Alone):** Density-based detectors collapse once poisoned points form dense regions (mean F1 $\le 0.084$, mean FNR $\ge 0.9394$, up to `2,473–2,546` total `FP + FN` errors), and Isolation Forest fails to provide operationally reliable filtering without prior knowledge of $\alpha$ (up to `2,578` total errors for `IF Cont` and `1,590` FN for `IF Auto` due to masking). External sanitization (physical sanity checks or human-in-the-loop auditing) is required before automated filtering.

---

## Repository Structure

```text
.
├── artigo/
│   ├── data-poisoning.tex                # Manuscript source (LaTeX / SBC template)
│   ├── data-poisoning.pdf                # Compiled manuscript (PDF)
│   ├── references.bib                    # BibTeX bibliography
│   ├── apresentacao-data-poisoning.odp   # Presentation slides (source)
│   ├── apresentacao-data-poisoning.pdf   # Presentation slides (PDF)
│   └── img/                              # Generated figures (graf-01 to graf-11)
├── code/
│   ├── analise.py                        # Executes Scenarios A & B (1%–30%) and exports CSV metrics
│   ├── graficos.py                       # Generates vector PDF and PNG figures into artigo/img/
│   ├── zyia-ev-charging-dataset.csv      # EV charging dataset (8,354 sessions)
│   ├── resultados-antes.csv              # Exported Scenario B metrics (TP, FP, FN, TN, FPR, FNR, F1, etc.)
│   └── resultados-depois.csv             # Exported Scenario A metrics (TP, FP, FN, TN, FPR, FNR, F1, etc.)
└── readme.md
```

### Generated Figures (`artigo/img/`)
* `graf-01-dataset-original.png`: Exploratory scatter plot ($\Delta\text{SoC}$ vs. charging duration).
* `graf-02` to `graf-07`: Per-scenario `Detected Anomalies vs. Ground Truth`, `F1-Score`, and `Precision / Recall / F1-Score` breakdowns (`antes` = Scenario B, `depois` = Scenario A).
* `graf-08-ground-truth-vs-detectado-comparativo.pdf`: Comparative 2×2 grid showing `Detected Anomalies vs. Ground Truth` (top) and total misclassifications `FP + FN` (bottom) across Scenarios B and A.
* `graf-09-comparativo-f1-antes-depois.pdf`: Comparative 1×2 F1-Score across Scenarios B and A.
* `graf-10-ground-truth-e-fp-fn-veneno-antes.pdf`: Side-by-side 1×2 view of `Detected Anomalies` and `Total (FP + FN)` for Scenario B only.
* `graf-11-ground-truth-e-fp-fn-veneno-depois.pdf`: Side-by-side 1×2 view of `Detected Anomalies` and `Total (FP + FN)` for Scenario A only.

---

## Dataset

The experiments use the public **Electric Vehicle Charging Demand Dataset** available on Kaggle:
* **Source:** [Ziya (2024) – Electric Vehicle Charging Demand Dataset](https://www.kaggle.com/datasets/ziya07/electric-vehicle-charging-demand-dataset)
* **Size:** 8,354 charging sessions collected across 20 charging stations (Jan 1, 2025 – Mar 29, 2025).

The dataset CSV is already included at `code/zyia-ev-charging-dataset.csv` for direct reproducibility.

---

## Getting Started

### 1. Environment & Dependencies

Experiments were executed on CPU (Intel Core i5-12450H, 16 GB RAM) using Python 3.10+. Install the required packages:

```bash
git clone https://github.com/fknaesel/data-poisoning.git
cd data-poisoning

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install scikit-learn pandas numpy kneed matplotlib seaborn
```

### 2. Running the Pipeline

Run the experimental benchmark (exports `TP`, `FP`, `FN`, `TN`, `Precision`, `Recall`, `F1-Score`, `FPR`, `FNR`, and `Tempo` to `code/resultados-antes.csv` and `code/resultados-depois.csv`):

```bash
python code/analise.py
```

Generate all figures (`graf-01` through `graf-11`) inside `artigo/img/`:

```bash
python code/graficos.py
```

---

## Citation

If you use this code or refer to our findings in your research, please cite:

```bibtex
@inproceedings{Knaesel2026DataPoisoningEV,
  author    = {Knaesel, Frank J. and Kniess, Janine},
  title     = {Mitigating Data Poisoning in EV Charging Behavior Modeling via Unsupervised Anomaly Detection},
  year      = {2026},
  note      = {Preprint / Conference Manuscript}
}
```

---

## Contact

* **Frank J. Knaesel** — `frank.knaesel@ifsc.edu.br` (Instituto Federal de Santa Catarina – Campus Jaraguá do Sul – Rau)
* **Janine Kniess** — `janine.kniess@udesc.br` (Universidade do Estado de Santa Catarina – PPGCAP)

## License

This project is released under the [MIT License](LICENSE) (update if you prefer another license).