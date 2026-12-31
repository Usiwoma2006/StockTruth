# StockTruth

A stockout-aware demand forecasting and replenishment engine for retailers and distributors.

**Status:** early development. Forecasting baselines and LightGBM work on one M5 store (CA_1). Stockout handling and replenishment are not built yet.

## Results (CA_1, three backtest windows)

Lower is better.

| Model | MAE | RMSE |
|---|---|---|
| 28-day moving average | 1.17, 1.12, 1.10 | 2.35, 2.26, 2.28 |
| LightGBM (Tweedie) | 1.18, 1.14, 1.13 | 2.30, 2.22, 2.20 |
| LightGBM + fresher features | 1.14, 1.09, 1.09 | 2.23, 2.16, 2.17 |

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install polars lightgbm
```

## Data

Download the [M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) files from Kaggle into `data/raw/`. The data is not included in this repo.

## Run

From the project folder:

```powershell
python -m pipeline.reshape
python -m pipeline.baselines
python -m pipeline.model
python -m pipeline.model_fresh
```