<h1 align="center">Ghazal</h1> 

<p align="center">
  <b>A machine learning model that finds where a process gets stuck.</b><br>
  Python | scikit-learn | pandas | Matplotlib
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/bottleneck-dark.svg">
    <img src="docs/images/bottleneck-light.svg" alt="Animation of work moving through a series of steps and getting stuck at step 6, which is flagged as the bottleneck" width="100%">
  </picture>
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

## Dashboard

See where work is stuck, which processes to look at first, and what the week ahead may look like. The dashboard runs on your own computer and follows your light or dark mode.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/dashboard-dark.jpg">
    <img src="docs/images/dashboard-light.jpg" alt="The Ghazal dashboard: a headline with the number of stuck processes, a chart of stuck work at each step, a 7-day forecast, a list of processes and the path of one process over time" width="100%">
  </picture>
</p>

### Start it

Run these from the project folder.

**macOS and Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r dashboard/requirements.txt
python dashboard/server.py
```

**Windows**

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r dashboard/requirements.txt
python dashboard/server.py
```

Then open **http://127.0.0.1:8000** in your browser. The first start can take a minute. Press `Ctrl+C` in the terminal to stop it.

Next time, you only need to activate `.venv` and run the last command.

### Read it

It opens with made-up sample data, so you can look around first.

| Part | What it tells you | What you can do |
|---|---|---|
| **Headline** | How many processes are stuck, and at which step | |
| **Where work is stuck** | Delayed and failed processes at each step | Click a step to list only its processes |
| **Next 7 days** | The expected share of stuck processes, against a 15% limit | Hover for each day, or choose **Show table** |
| **Processes** | The longest-stuck processes first | Filter by status, or search by ID |
| **Process** | One process over time, with the stuck period shaded | Click any row in the list to see it here |

### Check your own process log

1. Save your log as a `.csv` or `.xlsx` file with one row for each time a process was checked:

   ```csv
   process_id,time,step
   PERMIT-1,0,0
   PERMIT-1,6,1
   PERMIT-1,15,2
   ```

2. Choose **Add data**, then **Check a process log**, and pick your file.
3. Fill in the settings:
   - **Date of this log:** the day it describes.
   - **Last step:** the number of the final step, from 5 to 30.
   - **Time limit:** how long a process may take before it counts as overtime.
   - **Time unit:** what the `time` column is measured in.
4. Choose **Check log**.

Not sure about the format? Choose **Download an example file** in the same window.

### Get better results

- **Teach the model.** It starts out trained on made-up processes. To train it on yours, choose **Add data**, then **Teach the model**, and pick a file of finished processes with an extra `label` column: `success`, `delayed` or `failed`. You need at least 10 processes and two different labels.
- **Turn on the forecast.** It needs 14 days of history. Every log you check saves one day. To add past days at once, choose **Add daily history** and pick a file with the columns `date` and `stagnation_rate`, where 12% is `0.12`.

### Good to know

- **What is saved:** only the daily history, in `dashboard/data/history.csv`. To delete it, choose **Clear saved history** under the forecast. Uploaded logs and training are forgotten when the server stops.
- **New sample data** replaces what is on screen and resets the model. Your saved history stays.
- **What counts as stuck:** any process the model calls `delayed` or `failed`. The demo script's system report uses its own rules, so its rates can differ.
- **Limits:** 20 MB and 5,000 processes per file.
- **Keep it on your own computer.** It has no login.

### If something goes wrong

| Problem | Fix |
|---|---|
| `address already in use` | Another program is using port 8000. Start with `PORT=8001 python dashboard/server.py`, or on Windows `$env:PORT=8001; python dashboard/server.py`, then open that port instead. |
| `No module named ...` | Activate `.venv` and run the `pip install` line again. |
| "This file reaches step 14, but the last step is set to 10" | Set **Last step** to your real final step. |
| "The Ghazal server is not responding" | Start the server again and reload the page. |

To run its tests: `pip install pytest httpx`, then `python -m pytest dashboard`.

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
    classDef default stroke:#1fa463,stroke-width:2px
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


## Team SAQR — built for the Bureaucracy Buster challenge at the InnovateX TDRA Hackathon, American University of Sharjah.

- Mustafa Al-Abdullah: b00098830@aus.edu
- Chihab Ben Khadra: b00099008@aus.edu
- Ahmed Salah: b00098251@aus.edu
- Younis Elayan: b00099505@aus.edu

