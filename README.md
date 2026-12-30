# Five-Session Stock Return Forecasting on the S&P 1500

**Comparative financial machine learning research | Khalifa University | December 2026**

This project investigates whether machine learning can outperform simple statistical benchmarks when forecasting five-trading-session stock returns for unseen issuers and future time periods. The study compares Random Forest, Histogram Gradient Boosting and LSTM models, with rigorous separation of issuers, chronological validation, model selection and statistical uncertainty analysis.

**Authors:** Eisa Salem Alqubaisi, Omar Yazeed Siam, and Saeed Hatem Aldhaheri  
**Course:** COSC-621 — Data Science and Generative AI

[Research report (PDF)](report/research-report.pdf) · [Final evaluation notebook](notebooks/08_final_evaluation.ipynb) · [Results](outputs/final_evaluation/final_metrics.csv)

## Research design

- **Target:** Five-session forward log return, using a 21-session historical input window.
- **Models:** Random Forest (RF), Histogram Gradient Boosting (HGB), and Long Short-Term Memory (LSTM), compared with zero-return and historical-mean forecasts.
- **Features:** Returns-only (V1) versus returns plus volume, volatility, and drawdown indicators (V2).
- **Validation:** Expanding-window chronological validation with issuer-disjoint partitions; feature screening (2019–2021), hyperparameter tuning (2022–2023), shrinkage calibration (2024), and locked retrospective evaluation (January 2025–November 2026).
- **Uncertainty:** Paired date-block bootstrap intervals, with block lengths of 10, 20 and 60 sessions; sensitivity and subgroup analysis.

## Key findings

Results on the retrospective final holdout: **89,006 observations across 191 issuers**, with **600,000 fitting observations**. Skill is the percentage reduction in squared prediction error relative to the historical-mean benchmark; positive values are better.

| Method | RMSE | MAE | Skill vs. historical mean |
|---|---:|---:|---:|
| **Histogram Gradient Boosting** | **0.055208** | 0.037687 | **+0.0655%** |
| Historical Mean | 0.055226 | 0.037696 | 0.0000% |
| Constant Shrinkage | 0.055226 | 0.037696 | 0.0000% |
| Regime Shrinkage | 0.055226 | 0.037696 | 0.0000% |
| LSTM | 0.055231 | 0.037655 | -0.0153% |
| Random Forest | 0.055237 | 0.037705 | -0.0388% |
| Zero Return | 0.055247 | 0.037774 | -0.0737% |

**HGB attained the lowest observed RMSE, but none of the three ML models demonstrated a statistically significant RMSE improvement over the historical-mean baseline.** Returns-only features won the screening comparison for all three model families. Volatility-conditioned shrinkage did not improve on constant shrinkage.

![Final forecasting skill against historical mean](outputs/final_evaluation/figures/final_forecasting_skill.png)

![Paired date-block bootstrap confidence intervals](outputs/final_evaluation/figures/bootstrap_confidence_intervals.png)

The narrow performance differences illustrate why leakage-resistant evaluation, strong baselines, and statistical uncertainty matter for noisy financial time series. This is a retrospective forecasting study, not a live trading strategy or proof of profitability.

## Experimental workflow

| Notebook | Purpose |
|---|---|
| [01 — Data audit](notebooks/01_data_audit.ipynb) | Source integrity, security/issuer mapping, data quality, cleaning |
| [02 — Feature engineering](notebooks/02_feature_engineering.ipynb) | Historical return, volume and risk features; target construction |
| [03 — Dataset splitting](notebooks/03_dataset_splitting.ipynb) | Issuer-level and chronological splits, sampling and preprocessing |
| [04 — Baselines](notebooks/04_baselines.ipynb) | Zero-return and historical-mean benchmarks |
| [05 — Model screening](notebooks/05_model_screening.ipynb) | Feature configurations and model comparisons |
| [06 — Hyperparameter tuning](notebooks/06_hyperparameter_tuning.ipynb) | Optimization and selection across validation folds |
| [07 — Further experimentation](notebooks/07_further_experimenting.ipynb) | Regime-dependent and constant shrinkage calibration |
| [08 — Final evaluation](notebooks/08_final_evaluation.ipynb) | Locked holdout, uncertainty, sensitivity, and reproducibility checks |

```text
config/          Frozen experimental configuration
notebooks/       Eight documented research notebooks
src/             Reusable training, preprocessing and evaluation modules
data/manifests/  Audit records, source hashes, and split indices
outputs/         Recorded metrics, registries, and plots
report/          Research report
requirements.txt
```

## Setup and reproducibility

The original experiments used Python 3.11.18 on macOS/ARM64. Create a Python 3.11 environment, install the dependencies, then open Jupyter from the repository root:

```bash
python -m pip install -r requirements.txt
jupyter lab
```

For inspection, notebook outputs, figures, aggregate results, and configuration records are already included. Use the final notebook and report first. The [reproducibility manifest](outputs/final_evaluation/reproducibility_manifest.json) records the original software versions, source fingerprints, random seed, artifact hashes and integrity checks.

### Data and model artifacts

This public repository does **not** redistribute the raw market datasets, intermediate/processed price data, row-level prediction Parquet files, or serialized trained models. Obtain the original study datasets through their authorized sources and place the matching files in `data/raw/`:

- `source1_sp1500_constituents.csv` — S&P 1500 constituents
- `source2_yahoo_prices_volume.parquet` — historical price and volume observations
- `source3_yahoo_shares.csv` — shares outstanding
- `source4_yahoo_spy_calendar.parquet` — trading calendar
- `company-tickers` — SEC company ticker mapping used in the audit

The audit checks exact source hashes in `data/manifests/raw_manifest.json`; differently sampled or updated downloads are not identical to the original study snapshot. A complete run requires access to the original matching inputs and writing the generated intermediate datasets, model files and predictions locally; execute notebooks 01–08 in sequence. The archive's saved artifact directories can also be restored locally when available. Some existing frozen registries and hashes may require the original artifacts or a fresh experiment directory if a run changes them. The computation can be substantial. The published repository has not been rerun end-to-end on a new machine, and the original manifest reports that multi-seed stability and full training reproduction were not completed.

## Report

[Read the complete research report](report/research-report.pdf) for the methodology, results, confidence intervals, limitations, and references. Student identification numbers have been removed in the public copy; the three authors are credited above.
