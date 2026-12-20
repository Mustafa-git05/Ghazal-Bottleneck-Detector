<h1 align="center">Ghazal</h1>

<p align="center">
  <b>A machine learning model that finds where a process gets stuck.</b><br>
  Python | scikit-learn | pandas | Matplotlib
</p>

<p align="center">
  <img src="docs/images/bottleneck.svg" alt="Animation of work moving through a series of steps and getting stuck at step 6, which is flagged as the bottleneck" width="100%">
</p>

<p align="center">
  Built by <b>Team SAQR</b> for the <i>Bureaucracy Buster</i> challenge at the InnovateX TDRA Hackathon,<br>
  American University of Sharjah.
</p>

---

## What it does

Permits, approvals and support tickets all move through a series of steps. Ghazal looks at when each process reached each step, then works out which ones are in trouble and where.

- **Classifies each process** as `success`, `delayed` or `failed`.
- **Finds the bottleneck**, the step where a process most likely got stuck.
- **Checks the whole system** by measuring its success, failure and stagnation rates.
- **Forecasts the next 7 days** of stagnation from past daily results.

## Quick start

You need Python 3.9 or newer.

```
pip install -r requirements.txt
python ghazal_bottleneck_detector.py
```

This runs a full demo on made-up data, so you don't need your own to try it:

1. Creates 500 sample processes and trains the classifier on them.
2. Tests it on 100 new processes and prints the scores.
3. Prints a system health report and shows it as a chart.
4. Fills in 15 days of history, trains the forecaster and charts the next 7 days.

Close each chart window to let the demo continue. The demo's daily history is random, so its forecast shows how the feature works rather than a real prediction.

The demo also saves `sample_bottleneck_data.xlsx` and `system_health_history.csv`. Each run adds to the history file, so delete it if you want to start fresh.

## Using your own data

Your data needs one row for each time a process was checked:

| Column | Meaning |
|---|---|
| `process_id` | Which process the row belongs to |
| `time` | Time passed, as a number |
| `step` | The step it had reached, from 0 to `max_steps` |
| `label` | `success`, `delayed` or `failed`, only needed for training |

Load it from Excel, train the model, then check new processes:

```python
from ghazal_bottleneck_detector import BottleneckDetector, load_excel_data

detector = BottleneckDetector(max_steps=10, time_threshold=100)

detector.train(load_excel_data("past_processes.xlsx"))

new_data = load_excel_data("new_processes.xlsx")
predictions, probabilities = detector.predict(new_data)
print(predictions[["process_id", "predicted_label"]])
```

To find where one process got stuck:

```python
first_id = new_data["process_id"].iloc[0]
process = new_data[new_data["process_id"] == first_id]
step, details = detector.detect_bottleneck_step(process)
print(step, details)
```

| Setting | Meaning |
|---|---|
| `max_steps` | The final step of the process |
| `time_threshold` | How long a process can take before it counts as overtime |

## How it works

```mermaid
flowchart LR
    A["Process data"] --> B["Measure<br/>17 features"]
    B --> C["Classify<br/>each process"]
    A --> D["Find the<br/>stuck step"]
    B --> E["System<br/>health"]
    E --> F["Daily<br/>history"]
    F --> G["7-day<br/>forecast"]
```

| Part | Method |
|---|---|
| Classifier | Random forest with 100 trees |
| Bottleneck finder | Scores each step by how often work moved backward and how long it stayed there |
| Forecaster | Random forest with 200 trees, using the last 7 days and the date |

The features describe how each process moved, including:

- Total time, and time per step
- How often it went backward, and how far
- How often it slowed down or changed direction
- How steady its progress was
- How close it got to the final step

The classifier needs at least 10 processes to train, and the forecaster needs at least 8 days of history.

## Main methods

| Method | What it does |
|---|---|
| `train` | Trains the classifier on labelled processes |
| `predict` | Classifies new processes |
| `detect_bottleneck_step` | Finds the step where one process got stuck |
| `visualize_process` | Charts one process and its bottleneck |
| `analyze_system_health` | Reports on all processes together |
| `log_system_health` | Adds one day's report to the history file |
| `train_bottleneck_forecaster` | Trains the forecaster on that history |
| `forecast_bottlenecks_next_7_days` | Predicts stagnation for the next week |
| `plot_forecast` | Charts the forecast |

## Files

| File | Contents |
|---|---|
| `ghazal_bottleneck_detector.py` | The model and the demo |
| `requirements.txt` | Python packages it needs |
| `docs/images/bottleneck.svg` | The animation above |

## Team SAQR

- Chihab Ben Khadra
- Mustafa Al-Abdullah
- Younis Elayan
- Ahmed Salah
