# Modeling Volcanic Eruptions

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Rishithaa-48/volcanic-eruption-prediction/blob/main/notebooks/volcanic_eruption_prediction.ipynb)

Forecasting when a volcano will erupt and how strong the eruption will be, using tilt time-series and physical parameters from ten volcanoes. Semester project at Mahindra University (December 2025).

## Problem
1. **Time to eruption:** how much time remains before an eruption.
2. **Eruption intensity:** the tilt at eruption, as a measure of magnitude.

## Dataset
Observations from 10 volcanoes, each a row of 63 features: volcano ID, a window of 50 tilt readings, physical parameters (gravity, density, viscosity, pressure, magma properties), time left for explosion, and tilt at eruption. Windows are built with a sliding window (50 steps, stride 10).

## Models
| Model | Task |
|---|---|
| ARIMA (per volcano, ADF test + ACF/PACF for order selection) | Time-left and tilt forecasting baseline |
| GRU (128 → 64 units) | Eruption magnitude regression |
| CNN + GRU (Conv1D 32/64 → GRU 128/64) | Time-to-eruption classification: Near (≤200), Mid (201–600), Far (>600) |

## Results
- **ARIMA:** ARIMA(1,0,0) for most volcanoes and ARIMA(1,1,0) for Volcano 5; it captures short-term patterns but struggles with abrupt reset points (MAPE undefined because time-left reaches zero).
- **CNN+GRU classifier:** about 93% test accuracy on the 3-class task (see the notebook for the confusion matrix and report).
- **GRU magnitude:** see the notebook for MAE and error plots.

## Limitations
- The raw sensor windows showed little temporal structure, so the GRU models were trained on sequences reconstructed from an exponential template. The reconstruction depends on the targets, so the reported scores are a proof of concept and should not be read as real forecasting accuracy.
- Eruption timing was reframed as classification because direct regression was unreliable.
- Next steps: train on the raw windows, split train and test by volcano, and compare against classical baselines.

## Tech
Python, TensorFlow/Keras, Scikit-learn, Statsmodels, SciPy, Pandas, NumPy, Matplotlib, Seaborn

## Run
Open the notebook in Google Colab (badge above) and run all cells. The dataset file is not included; add a data link here.
