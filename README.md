# HOK Virtual Coach: Hybrid Draft Pick Recommendation Model for Honor of Kings (ARM + LSTM + MLP)

[![Dataset DOI](https://img.shields.io/badge/Mendeley%20Data%20DOI-10.17632%2F9rsnbfn97y.1-blue)](https://doi.org/10.17632/9rsnbfn97y.1)
[![Kaggle Dataset](https://img.shields.io/badge/Kaggle-Dataset-20BEFF)](https://www.kaggle.com/datasets/adiyatmaadmaja/honor-of-kings-professional-dataset-20252026)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

Official code repository for the undergraduate thesis **"HOK Virtual Coach: Draft Pick Recommendation Model for Honor of Kings Game Based on Association Rule Mining (ARM) and Long Short-Term Memory (LSTM)"** at the Bachelor of Information Systems Study Program, Department of Mathematics, Faculty of Science and Technology, Universitas Airlangga (2026).

---

## Overview

In professional **Honor of Kings (HOK)** tournaments, the pre-match draft pick phase follows an 18-step alternating ban-and-pick sequence (`b1-b2-b1-b2-p1-p2-p2-p1-p1-p2-b2-b1-b2-b1-p2-p1-p1-p2`) under Global Ban & Pick rules. This project implements a **Two-Tier Hybrid** recommendation architecture that combines:

1. **Association Rule Mining (ARM — Apriori):** Extracts **135,695 historical rules** across five contextual rule bases (*Synergy Base*, *Counter Base*, *Meta Ban*, *Combo Breaker*, and *Anti-Counter*).
2. **Long Short-Term Memory (LSTM):** Learns chronological draft dependencies across 17-step pre-padded prefix sequences to predict the next hero.
3. **Role Constraint Filter & Dynamic Weighted Fusion:** Enforces balanced five-role team compositions (*Clash Lane*, *Jungler*, *Mid Lane*, *Farm Lane*, *Roamer*), applies Max Normalization to ARM scores, prioritizes Tier-1 candidate intersections (with Tier-2 weighted-average fallback), and adapts fusion weights $(w_{\text{arm}}, w_{\text{lstm}})$ across the four draft phases (`0.70/0.30` in Ban 1, `0.60/0.40` in Pick 1, `0.40/0.60` in Ban 2, `0.30/0.70` in Pick 2).
4. **Multi-Layer Perceptron (MLP):** Estimates Blue Side win probability from signed multi-hot encoded line-ups (`+1` Blue, `-1` Red, `0` unpicked) as an internal comparative evaluator across 1,800 simulated drafts.

---

## Primary Dataset

The primary dataset (**Indonesia Kings Laga / IKL Honor of Kings Professional Draft Pick Dataset, 2025–2026**) comprises **569 raw professional matches** (**10,242 draft actions**) across `Spring_2025`, `Fall_2025`, and `Spring_2026` along with a static reference table of **113 unique heroes** (`hero_list.csv`), validated via three-stage triangulation against Liquipedia and official YouTube VOD broadcasts. Filtering 10 matches containing tournament-rule missing values (*No Ban Penalties* and *Game 7 Ultimate Battle Blind Pick*) plus 1 anomaly match (`Match_20250413_23`) yields the **558 clean standard-draft matches (10,044 draft actions)** used for modeling.

* **Canonical Archive (Mendeley Data DOI):** [https://doi.org/10.17632/9rsnbfn97y.1](https://doi.org/10.17632/9rsnbfn97y.1)
* **Community Mirror (Kaggle Datasets):** [https://www.kaggle.com/datasets/adiyatmaadmaja/honor-of-kings-professional-dataset-20252026](https://www.kaggle.com/datasets/adiyatmaadmaja/honor-of-kings-professional-dataset-20252026)

> **Note:** In `Data/`, `ikl_draft_all_seasons_raw.csv` is the exact consolidation of `ikl_draft_Spring_2025.csv`, `ikl_draft_Fall_2025.csv`, and `ikl_draft_Spring_2026.csv`. Do not concatenate them together, as doing so will duplicate the matches.

---

## Repository Structure

```text
HoK-Virtual-Coach/
├── Data/
│   ├── hero_list.csv                                # Static reference table (113 heroes from HOK Camp)
│   ├── ikl_draft_all_seasons_raw.csv                # Consolidated raw draft dataset (569 matches, 10,242 rows)
│   ├── ikl_draft_Spring_2025.csv                    # Raw IKL Spring 2025 (187 matches, 3,366 rows)
│   ├── ikl_draft_Fall_2025.csv                      # Raw IKL Fall 2025 (177 matches, 3,186 rows)
│   ├── ikl_draft_Spring_2026.csv                    # Raw IKL Spring 2026 (205 matches, 3,690 rows)
│   ├── Liquipedia_Spring_2025.csv                   # Secondary Liquipedia hero stats (Spring 2025)
│   ├── Liquipedia_Fall_2025.csv                     # Secondary Liquipedia hero stats (Fall 2025)
│   ├── Liquipedia_Spring_2026.csv                   # Secondary Liquipedia hero stats (Spring 2026)
│   ├── Liquipedia_Ringkasan_Spring_2025.csv         # Secondary Liquipedia macro summary (Spring 2025)
│   ├── Liquipedia_Ringkasan_Fall_2025.csv           # Secondary Liquipedia macro summary (Fall 2025)
│   ├── Liquipedia_Ringkasan_Spring_2026.csv         # Secondary Liquipedia macro summary (Spring 2026)
│   ├── draft_combined_cleaned.csv                   # Cleaned & integrated dataset (558 matches, 10,044 rows)
│   ├── hero_data.csv                                # Enriched hero metadata & aggregate win-rate stats (HWR)
│   ├── arm_picks_cleaned.csv                        # Filtered pick actions for ARM (5,580 rows)
│   ├── arm_bans_cleaned.csv                         # Filtered ban actions for ARM (4,464 rows)
│   ├── X_lstm.npy                                   # Pre-padded LSTM input sequences (9,486 x 17)
│   ├── y_lstm.npy                                   # LSTM next-hero targets (9,486,)
│   ├── groups_lstm.npy                              # Match_Sequence group IDs for 5-Fold GroupKFold
│   ├── X_mlp.npy                                    # Signed multi-hot line-up vectors (558 x 114)
│   ├── y_mlp.npy                                    # Binary match outcome targets (558,)
│   └── global_parameters.pkl                        # LabelEncoder vocabulary (114) & max sequence length (17)
├── Model/
│   ├── lstm_draft_pick_model.keras                  # Final LSTM model trained for 12 epochs on all 558 matches
│   └── mlp_match_prediction_model.keras             # Final MLP evaluator trained for 13 epochs on all 558 matches
├── Notebooks/
│   ├── 1.Persiapan_Data.ipynb                       # Validation, triangulation, cleaning, encoding & padding
│   ├── 2.ARM-Model.ipynb                            # Apriori rule mining for 5 contextual rule bases
│   ├── 3.RNN-LSTM-Model.ipynb                       # 5-Fold GroupKFold CV & final LSTM training
│   ├── 4.MLP-Model.ipynb                            # 5-Fold KFold CV, OOF evaluation & final MLP training
│   └── 5.Integrasi-dan-Evaluasi-Sistem.ipynb        # Two-Tier Hybrid integration & 1,800-iteration simulation
├── Output/
│   ├── ARM/                                         # Extracted rules (allies, counters, meta_ban, combo_breaker, anti_counter)
│   ├── LSTM/                                        # 5-Fold GroupKFold split details & 30-epoch/12-epoch training logs
│   ├── MLP/                                         # 5-Fold KFold split details, 558-match OOF predictions & training logs
│   └── Validasi_Data/                               # Macro/micro triangulation, hero stats & 5% chronological audit logs
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Installation & Environment Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/AdiyatmaAdmaja/HoK-Virtual-Coach.git
   cd HoK-Virtual-Coach
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Core libraries: `pandas`, `numpy`, `tensorflow`, `scikit-learn`, `matplotlib`, `mlxtend`, and `jupyter`.)*

---

## Reproducing the Pipeline

Execute the Jupyter notebooks inside `Notebooks/` in sequential order:

1. **`Notebooks/1.Persiapan_Data.ipynb`** — Runs macro/micro triangulation against Liquipedia archives (saving audit logs to `Output/Validasi_Data/`), cleans the 569 raw matches into 558 clean matches, builds the 114-token Hero Vocabulary, and exports preprocessed datasets (`Data/*.csv`, `Data/*.npy`, `Data/global_parameters.pkl`).
2. **`Notebooks/2.ARM-Model.ipynb`** — Runs Apriori (`min_support=0.0001`) to generate all 5 contextual rule bases and saves them under `Output/ARM/`.
3. **`Notebooks/3.RNN-LSTM-Model.ipynb`** — Evaluates the LSTM model via 5-Fold GroupKFold CV (`random_state=42`), logs metrics to `Output/LSTM/`, and trains the final model (`Model/lstm_draft_pick_model.keras`) for 12 epochs.
4. **`Notebooks/4.MLP-Model.ipynb`** — Evaluates the MLP match predictor via 5-Fold KFold CV (`random_state=42`), exports out-of-fold predictions to `Output/MLP/`, and trains the final evaluator (`Model/mlp_match_prediction_model.keras`) for 13 epochs.
5. **`Notebooks/5.Integrasi-dan-Evaluasi-Sistem.ipynb`** — Integrates the Role Constraint Filter, ARM rule bases, and LSTM predictions into the Two-Tier Hybrid architecture, runs step-by-step trace diagnostics, and executes 1,800 turn-based draft simulations evaluated by the MLP model.

---

## Summary of Experimental Results

### Component Evaluation (558 Clean Matches)

| Component | Validation Protocol | Key Results |
|---|---|---|
| **ARM (Apriori)** | Full clean corpus (`min_support = 0.0001`) | **135,695 rules** (Synergy: 79,402; Counter: 3,691; Meta Ban: 19,706; Combo Breaker: 16,160; Anti-Counter: 16,736) |
| **LSTM** | 5-Fold GroupKFold CV (Epoch 12) | Val Loss: `3.5635 ± 0.0166` \| Top-1: **11.51%** \| Top-3: **25.56%** \| Top-5: **35.59%** |
| **MLP Evaluator** | 5-Fold KFold CV (Epoch 13) | Val Loss: `0.6983 ± 0.0075` \| Accuracy: **50.72%** \| Precision: **53.33%** \| Recall: **59.87%** \| F1-Score: **54.59%** |

### Line-Up Simulation Results (1,800 Iterations Across 18 Scenarios)

Blue Side MLP-predicted win rates (100 iterations per configuration):

| Blue Side Strategy | Red Side Baseline | Top-1 | Top-3 | Top-5 | Mean Across Top-K |
|---|---|---:|---:|---:|---:|
| **ARM** | Highest Win Rate (HWR) | 60% | 63% | 75% | 66.00% |
| **ARM** | Random Draft (RD) | 84% | 72% | 76% | 77.33% |
| **LSTM** | Highest Win Rate (HWR) | 62% | 61% | 74% | 65.67% |
| **LSTM** | Random Draft (RD) | 79% | 73% | 73% | 75.00% |
| **Hybrid (ARM–LSTM)** | Highest Win Rate (HWR) | **82%** | **70%** | 74% | **75.33%** |
| **Hybrid (ARM–LSTM)** | Random Draft (RD) | 72% | **82%** | **82%** | **78.67%** |

Overall mean MLP-predicted win rate: **Hybrid 77.00%** vs. **ARM 71.67%** and **LSTM 70.33%**.

> **Methodological Scope:** Because simulation outcomes are evaluated internally using the trained MLP predictor (50.72% validation accuracy), these results demonstrate architectural proof of concept rather than proven actual in-game win-rate gains, which remain subject to player execution and require live-match validation.

---

## Disclaimer & Acknowledgements

This project and dataset are independent, non-commercial academic compilations created for research and educational purposes from publicly broadcast tournament matches and public statistics portals. They are not affiliated with, endorsed by, or sponsored by TiMi Studio Group, Level Infinite, Tencent Games, or the organizers of Indonesia Kings Laga.

The author gratefully acknowledges academic supervision from **Eto Wuryanto** and **Taufik**, as well as constructive feedback encouraging open dataset publication from **Eva Hariyanti** and **Nania Nuzulita** (Information Systems Study Program, Universitas Airlangga).

---

## License & Citation

* **Source Code & Notebooks:** Released under the **MIT License**.
* **Primary Dataset (`Data/hero_list.csv`, `Data/ikl_draft_*.csv`):** Released under **Creative Commons Attribution 4.0 International (CC BY 4.0)**.

If you use the dataset or code in your research, please cite the canonical Mendeley Data archive:

**APA Format:**
> Admaja, A. (2026). *Indonesia Kings Laga (IKL) Honor of Kings Professional Draft Pick Dataset (2025–2026)* [Data set]. Mendeley Data, V1. https://doi.org/10.17632/9rsnbfn97y.1

**BibTeX:**
```bibtex
@dataset{admaja2026ikl_hok_draft,
  author       = {Admaja, Adiyatma},
  title        = {{Indonesia Kings Laga (IKL) Honor of Kings Professional Draft Pick Dataset (2025--2026)}},
  year         = {2026},
  publisher    = {Mendeley Data},
  version      = {V1},
  doi          = {10.17632/9rsnbfn97y.1},
  url          = {https://doi.org/10.17632/9rsnbfn97y.1}
}
```