# 🚆 Indian Railways Delay Prediction

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LightGBM](https://img.shields.io/badge/Baseline-LightGBM-02569B)](https://lightgbm.readthedocs.io/)
[![uv](https://img.shields.io/badge/Package%20Manager-uv-DE5FE9)](https://docs.astral.sh/uv/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

Forecasts the delay at every remaining stop of a running Indian Railways train. Each stop receives **10th, 50th, and 90th percentile** delay forecasts, and the live predictor translates these into per-stop arrival and departure ETAs.

---

## 👥 Authors & Academic Context

- **Authors:** **Aryan Vora**, **Saurabh Kumar Yadav**, **Ritika Rajak**
- **Program:** Minor Project for the Minor in Applied Machine Learning, School of Electronics Engineering, **Kalinga Institute of Industrial Technology (Deemed to be University)**
- **Supervisor:** Prof. Pravin Kumar Samanta, Assistant Professor (II), School of Electronics Engineering

---

## 📊 Dataset

Training uses [`yadavsaurabh/indian-railways-runs`](https://huggingface.co/datasets/yadavsaurabh/indian-railways-runs) on Hugging Face:
- **204,074,293** stop records across **12,935** trains and **9,701** stations
- Coverage: **January 2020 – September 2026**
- Harvested from the public `whereismytrain.in` `live_status` cache using [`yadavsaurabh1/train-data`](https://github.com/yadavsaurabh1/train-data)

---

## 📈 Results

Evaluated on the **March – August 2026** test split (**17.4M predicted stops**):
- **MAE** is in minutes (median forecast error).
- **10–90 Coverage** measures the share of actual delays falling within the predicted 10th–90th percentile interval (target: `0.80`).

| Model | MAE (min) | 10–90 Coverage |
|---|---|---|
| Persistence (current delay carried forward) | 28.05 | – |
| Current delay, or historical delay when unknown | 22.26 | – |
| Route Transformer (7.8M parameters) | **14.69** | 0.785 |
| Route Transformer + stop-to-stop traffic tokens (101.1M parameters, training) | 14.83 | **0.799** |

---

## 🗂️ Project Structure

| Path | Description |
|---|---|
| `src/ingest.py` | Converts raw CSVs to typed Parquet (one file per train), partitioned by month |
| `src/common.py` | Shared cleaning rules; recomputes delay as `actual - scheduled` (since source omits delays `< 2 min`) |
| `src/build_static.py`, `src/build_history.py` | Station/train vocabularies, rake-link pairs, station congestion, and strictly causal 90-day train history |
| `src/fetch_weather.py` | Daily weather per 0.5° × 0.625° grid cell from NASA POWER |
| `src/build_month.py` | Training samples: a journey cut at random time *t*, plus nearby trains around its next 6 halts as known at *t* |
| `src/build_segments.py` | Stop-to-stop traffic tokens: other trains recently on each upcoming stretch |
| `src/pack.py`, `src/features.py` | Flat memory-mapped arrays and shared model inputs for training and live inference |
| `src/model.py`, `src/train.py` | Route Transformer with quantile outputs, trained on Apple GPUs (MPS) |
| `src/ablate.py`, `src/lgbm_baseline.py` | Ablation of other-train inputs and LightGBM benchmark |
| `src/live.py`, `src/predict.py` | Live client for `live_status` / `live_station` endpoints and per-stop ETA predictor |
| `scripts/` | Training-machine job scripts in execution order |

---

## 🚀 Quick Start

The environment uses **Python 3.12** managed with [uv](https://docs.astral.sh/uv/). Run the following commands inside `src/`:

```sh
uv sync
uv run python ingest.py all --workers 8      # after downloading the dataset into data/raw
uv run python build_static.py && uv run python build_history.py
uv run python build_month.py --skip-done && uv run python fetch_weather.py
uv run python build_segments.py && uv run python pack.py
uv run python train.py --smoke               # wiring check
uv run python train.py                       # baseline model
uv run python predict.py 12624 04-11-2026    # live per-stop forecast
```

> **Note:** The scripts in `scripts/` were run on the training machine where this code lived in `src_v2/`. Update that path if you rerun them directly.

---

## 📄 License

[GPL-3.0](https://www.gnu.org/licenses/gpl-3.0)
