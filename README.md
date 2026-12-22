# AQUAIR: PM2.5 forecast and alarm for a trout hatchery

In a closed hatchery room with trout ponds in Azrou, Morocco, air quality gets worse around feeding and cleaning times, and staff need a warning before it gets bad. This student project predicts PM2.5 15 minutes ahead from sensor history, shows it on a dashboard, and sends a Telegram alert when the current or predicted value reaches 35 µg/m³.

**Main finding: the model does not beat the simplest baseline.** Assuming PM2.5 will be the same in 15 minutes is more accurate than the XGBoost model, on the test split and in every backtest fold.

<!-- Screenshot 1: docs/dashboard-normal.png -->

## Results

Last 20% of the data in time order (4,763 rows, 23 Dec 2024 to 9 Jan 2025):

| Method | MAE (µg/m³) | RMSE | R2 |
| --- | ---: | ---: | ---: |
| **Persistence: PM2.5 stays as it is now** | **0.51** | **0.94** | **0.986** |
| Previous reading (5 min old) | 0.54 | 1.06 | 0.982 |
| Mean of the last hour | 0.60 | 1.35 | 0.972 |
| XGBoost (the deployed model) | 1.27 | 2.35 | 0.913 |

Expanding-window backtest (9 consecutive folds of up to 7 days, trained only on earlier data, mean ± standard deviation over folds):

| Method | MAE | RMSE | R2 | F1 for PM2.5 ≥ 35 (5 folds with events) |
| --- | ---: | ---: | ---: | ---: |
| **Persistence** | **0.98 ± 0.90** | **4.39 ± 6.50** | **0.88 ± 0.09** | **0.96 ± 0.03** |
| XGBoost | 3.28 ± 3.50 | 8.84 ± 10.38 | -1.53 ± 6.14 | 0.93 ± 0.05 |

### Does it warn earlier?

A forecast is only useful to the alarm when PM2.5 is below 35 now and will be at or above 35 in 15 minutes. Persistence can never catch these cases.

| Data | Such cases | Caught by XGBoost | False early warnings |
| --- | ---: | ---: | ---: |
| Test split | 3 | 0 | 10 |
| All backtest folds | 41 | 10 | 160 |

Three cases are too few to conclude anything from the test split. In the backtest the model gives some early warnings that persistence cannot, at about 16 false ones for each correct one. Most catches come from a single fold and most false warnings from another, so these rates are not stable.

### Why the baseline is so strong

- PM2.5 changes slowly: 0.5 µg/m³ on average over 15 minutes in the test period.
- The test period is calm: mean 8 µg/m³ and maximum 50, against 21 and 505 in the training period. Only 69 test rows reach 35 µg/m³.
- The model is not given the current PM2.5 value, only the two previous readings and the 1-hour mean. Adding it reduces the error but does not close the gap.
- The saved model's score depends on the random seed and thread count. Ten single-threaded refits with the same hyperparameters gave MAE 1.22 to 1.99 (median 1.45).

The full evaluation, including the leakage and gap checks, is in [training.ipynb](training.ipynb).

## What is real and what is simulated

| Part | Status |
| --- | --- |
| `dataset/` | Real readings from one hatchery room, Oct 2024 to Jan 2025 |
| Model training and all results above | Computed on the real readings |
| `simulate_sensors.py` and the dashboard demo buttons | **Simulated.** They generate synthetic values for four scenarios |
| `live_sensor.csv` | **Simulated** unless you connect a sensor that appends rows to it. Created locally, not in the repo |
| Telegram alerts | Really sent, but triggered by whatever is in `live_sensor.csv` |

The system has not been connected to a live sensor or tested with hatchery staff.

## Quickstart

Tested with Python 3.11 on Windows. No API keys are needed.

```powershell
git clone https://github.com/AbdoIR/AQUAIR-Live-Forecast.git
cd AQUAIR-Live-Forecast
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python simulate_sensors.py --reset --scenario high
.venv\Scripts\python model_interface.py
```

On Linux or macOS use `.venv/bin/python`. Open <http://127.0.0.1:8000>. The page loads React from a CDN, so it needs an internet connection.

To print the alert without sending it, run this in a second terminal:

```powershell
.venv\Scripts\python alarm_monitor.py --dry-run --force
```

### Optional: Telegram and AI analysis

Copy `telegram.env.example` to `telegram.env` (ignored by git), fill in your values, and set `LIVE_SENSOR_CSV` to a real path or delete that line. With Telegram configured, the open dashboard sends alerts by itself. The "Analyze" feature needs an NVIDIA API key and sends a summary of recent readings to NVIDIA's API.

## How it works

1. `preprocessing.ipynb` merges the two raw files onto a 5-minute grid and fills gaps of up to two readings from each side.
2. `feature_eng.ipynb` adds time of day, the two previous PM2.5 and CO2 readings, rolling means, and humidity × temperature.
3. `training.ipynb` tunes XGBoost, Random Forest and LightGBM, then runs the baselines, alarm evaluation and backtest. `model_comparison_plots.ipynb` draws the figures. The notebook does not overwrite `models/best_model.pkl`; its XGBoost search reproduces that model's test scores on a 16-thread machine, and other thread counts give slightly different trees.
4. `model_interface.py` serves the dashboard and predicts once 13 live rows are available.
5. `alarm_monitor.py` can send alerts without the dashboard. Both use `max(current PM2.5, predicted PM2.5)`, so a low forecast never hides a high reading.

| PM2.5 (µg/m³) | Level |
| ---: | --- |
| 0 to 12 | Normal / Good |
| 12 to 35 | Moderate |
| 35 to 55 | High Pollution (alerts start here) |
| 55 and above | Unhealthy |

<!-- Screenshots 2 and 3, side by side: docs/dashboard-alert.png and docs/telegram-alert.png -->

## Limitations

- One room, one sensor, 85 days with data. Nothing here shows that the results carry over to another site.
- The dataset paper gives the PM accuracy of the sensor as ±15 µg/m³ or 15%, which is large next to a 35 µg/m³ threshold.
- Rows above 35 µg/m³ come in long runs from a few episodes, so row-level precision and recall are not counts of independent events.
- The backtest uses hyperparameters tuned on the first 80% of the data, which slightly favours XGBoost.

## Dataset and citation

The data is the **AQUAIR** dataset by Youssef Sabiri, Walid Houmaidi, Ouail El Maadi and Yousra Chtouki (Al Akhawayn University), collected at Amghass Station 3, Azrou, Morocco. It is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This project is not affiliated with or endorsed by the authors.

- Paper: [arXiv:2509.24069](https://arxiv.org/abs/2509.24069)
- Data: [doi.org/10.6084/m9.figshare.28934375.v1](https://doi.org/10.6084/m9.figshare.28934375.v1)

**Changes made:** `AQUAIR_1.csv` and `AQUAIR_2.csv` are the source files. `aquair_merged_5min.csv` merges them, converts timestamps to UTC+1, puts them on a 5-minute grid and interpolates short gaps. `aquair_final.csv` adds the features and the 15-minute target and drops incomplete rows. Both derived files are shared under CC BY 4.0 too.

```bibtex
@misc{sabiri2025aquair,
  title         = {AQUAIR: A High-Resolution Indoor Environmental Quality Dataset for Smart Aquaculture Monitoring},
  author        = {Sabiri, Youssef and Houmaidi, Walid and El Maadi, Ouail and Chtouki, Yousra},
  year          = {2025},
  eprint        = {2509.24069},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG}
}
```

## License

The code is under the [MIT License](LICENSE). The files in `dataset/` are not: they stay under CC BY 4.0, as described above.
