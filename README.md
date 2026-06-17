# AQUAIR PM2.5 Forecast + Alarm

Live PM2.5 warning system for a hatchery. The model predicts PM2.5 15 minutes ahead from live sensor history, then sends Telegram alerts when the current or predicted PM2.5 risk is dangerous.

## Main Features

- 15-minute PM2.5 forecasting
- Live CSV-based sensor monitoring
- Warm-up rule: prediction starts after 13 live rows
- Conservative alarm logic: `risk_pm25 = max(current_pm25, predicted_pm25)`
- Telegram alerts for dangerous PM2.5
- React dashboard served by `model_interface.py`
- Sensor simulation for local demonstration
- AI consultation endpoint for dashboard analysis

## Project Files

```text
model_interface.py              API server + dashboard backend
frontend/react_dashboard.html   Dashboard UI
alarm_monitor.py                Telegram alarm monitor
telegram_alarm.py               Telegram sender
simulate_sensors.py             Local live sensor simulator
config.py                       telegram.env loader
training.ipynb                  Model training
model_comparison_plots.ipynb    Model comparison plots
preprocessing.ipynb             Data cleaning / exploration
feature_eng.ipynb               Feature engineering
dataset/                        Input datasets
models/                         Saved model + metadata
```

## Dataset

Dataset source: https://figshare.com/articles/dataset/AQUAIR_Dataset/28934375/1

Live CSV columns:

```text
timestamp(UTC+1),score,temp,humid,co2,voc,pm25,pm10
```

Production inference uses only live CSV rows. It does not use old training rows as recent context.

## Models

Models compared in `training.ipynb`:

- XGBoost
- Random Forest
- LightGBM

The best model artifact and metadata are stored in `models/`.

## How It Works

```text
Sensor readings
      |
      v
Clean and organize data
      |
      v
Create useful history signals
      |
      v
Train and compare models
      |
      v
Predict PM2.5 in 15 minutes
      |
      v
Show dashboard + send alert if dangerous
```

## Feature Engineering

The model does not use only the current row. It also looks at recent history.

| Feature idea           | Simple meaning                              |
| ---------------------- | ------------------------------------------- |
| Time of day            | Pollution can change depending on the hour  |
| PM2.5 lag              | What PM2.5 was in previous readings         |
| CO2 lag                | What CO2 was in previous readings           |
| Rolling averages       | The recent 30-minute / 1-hour air trend     |
| Humidity x temperature | Combined effect of humidity and temperature |

The prediction target is PM2.5 shifted 15 minutes into the future.

## Training Process

We used a chronological split because this is time-series data. The models were compared using:

| Metric | Meaning                                   |
| ------ | ----------------------------------------- |
| MAE    | Average prediction error                  |
| RMSE   | Larger penalty for big mistakes           |
| R2     | How well the model explains PM2.5 changes |

The best model is saved and used by the live interface.

## Live Prediction Rule

```text
13 live rows required
= 12 previous readings + 1 current reading
```

This prevents the system from using old training data as fake live context. In real use, every prediction is built only from the live sensor CSV.

## Run Interface

```powershell
python model_interface.py
```

Open `http://127.0.0.1:8000`.

## Warning Bands

| PM2.5 ug/m3 | Level          |
| ----------: | -------------- |
|        0-12 | Normal / Good  |
|       12-35 | Moderate       |
|       35-55 | High Pollution |
|         55+ | Unhealthy      |

Telegram alerts start at `35 ug/m3` by default.

## Optional Configuration

Local settings are stored in `telegram.env`, including Telegram credentials, hatchery name, alarm threshold, live CSV path, and optional AI consultation settings.
