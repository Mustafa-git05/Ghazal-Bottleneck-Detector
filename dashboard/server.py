"""Ghazal dashboard: a small local API over BottleneckDetector, plus the web page.

Run from the project folder:  python dashboard/server.py
"""

import io
import logging
import os
import sys
import threading
from datetime import date as Date, timedelta
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")  # the server never opens chart windows
HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    print("Starting Ghazal. The first start can take a minute.", flush=True)
sys.path.insert(0, str(HERE.parent))

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from sklearn.model_selection import train_test_split
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ghazal_bottleneck_detector import BottleneckDetector, BottleneckDetectorError

logging.getLogger("ghazal_bottleneck_detector").setLevel(logging.CRITICAL)

LABELS = ("success", "delayed", "failed")
ALERT_RATE = 0.15        # same limit analyze_system_health uses for stagnation
MIN_HISTORY_DAYS = 14    # fewer than this leaves almost nothing to learn from
MAX_BYTES = 20 * 1024 * 1024
MAX_PROCESSES = 5000
HISTORY_PATH = Path(os.environ.get("GHAZAL_HISTORY", HERE / "data" / "history.csv"))


class Detector(BottleneckDetector):
    """The project's detector, with rolling averages that only use earlier days.

    The original averages include the day being predicted, so the forecaster is
    shown part of the answer while it trains.
    """

    def build_time_series_features(self, history_df, target_col="stagnation_rate", max_lag=7):
        df, X, y, cols = super().build_time_series_features(history_df, target_col, max_lag)
        for days in (3, 7):
            lags = [f"{target_col}_lag_{i}" for i in range(1, days + 1)]
            df[f"{target_col}_roll_mean_{days}"] = df[lags].mean(axis=1)
        return df, df[cols], y, cols


# ---------------------------------------------------------------- reading files

def bad(message):
    return HTTPException(status_code=422, detail=message)


def read_table(upload: UploadFile) -> pd.DataFrame:
    raw = upload.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise bad("This file is over 20 MB. Split it into smaller files.")
    if not raw:
        raise bad("This file is empty.")
    name = (upload.filename or "").lower()
    try:
        if name.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(raw), dtype={"process_id": str})
        elif name.endswith(".xlsx"):
            df = pd.read_excel(io.BytesIO(raw), dtype={"process_id": str})
        else:
            raise bad("Use a .csv or .xlsx file.")
    except HTTPException:
        raise
    except Exception:
        raise bad("This file could not be read. Check that it opens as a normal table.")
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def require(df, columns):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise bad(f"Missing column{'s' if len(missing) > 1 else ''}: {', '.join(missing)}.")


def clean_log(df, max_steps, labelled=False):
    """Return (clean rows, number of unreadable rows left out)."""
    columns = ["process_id", "time", "step"] + (["label"] if labelled else [])
    require(df, columns)
    df = df[columns].copy()
    before = len(df)
    df["process_id"] = df["process_id"].astype("string").str.strip().replace("", pd.NA)
    for c in ("time", "step"):
        df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["process_id", "time", "step"])
    if df.empty:
        raise bad("No usable rows. Time and step must both be numbers.")
    df["process_id"] = df["process_id"].astype(object)
    if df["step"].min() < 0:
        raise bad("Steps cannot be negative.")
    if df["step"].max() > max_steps + 0.5:
        raise bad(f"This file reaches step {df['step'].max():g}, but the last step is set to "
                  f"{max_steps}. Change the last step and try again.")
    if df["process_id"].nunique() > MAX_PROCESSES:
        raise bad(f"This file has more than {MAX_PROCESSES:,} processes. Split it into smaller files.")
    if labelled:
        df["label"] = df["label"].astype("string").str.strip().str.lower().astype(object)
        unknown = sorted({str(v) for v in df["label"].unique()} - set(LABELS))
        if unknown:
            raise bad(f"Labels must be success, delayed or failed. Found: {', '.join(unknown[:3])}.")
    return df.reset_index(drop=True), before - len(df)


# --------------------------------------------------------------------- analysis

def build_model(settings, labelled=None):
    """Train the classifier on a labelled log, or on generated samples without one."""
    det = Detector(settings["max_steps"], settings["time_threshold"])
    source = "sample" if labelled is None else "file"
    data = det.generate_sample_data(500) if labelled is None else labelled
    accuracy = None
    if labelled is not None:
        per_process = data.groupby("process_id")["label"].first()
        if per_process.nunique() < 2:
            raise bad("The file needs at least two different labels to learn from.")
        try:
            fit_ids, test_ids = train_test_split(per_process.index, test_size=0.2, random_state=42,
                                                 stratify=per_process)
            det.train(data[data["process_id"].isin(fit_ids)])
            check, _ = det.predict(data[data["process_id"].isin(test_ids)])
            accuracy = {"correct": int((check["label"] == check["predicted_label"]).sum()),
                        "total": len(check)}
        except (ValueError, BottleneckDetectorError):
            accuracy = None  # too few processes to hold any back
    trained = det.train(data)
    return det, {"source": source, "processes": len(trained), "accuracy": accuracy}


def stuck_window(points, step):
    at = points[(points["step"] - step).abs() < 0.5]["time"]
    return [float(at.min()), float(at.max())] if len(at) else None


def analyse(det, df):
    feats, probs = det.predict(df)
    classes = list(det.model.classes_)
    groups = {k: g.sort_values("time") for k, g in df.groupby("process_id", sort=False)}
    processes, traces = [], {}
    for row, p in zip(feats.to_dict("records"), probs):
        pid, status = str(row["process_id"]), row["predicted_label"]
        points = groups[row["process_id"]]
        step = info = window = None
        if status != "success":  # healthy processes have no bottleneck to report
            step, info = det.detect_bottleneck_step(points)
            if info and not info["time_spent"] and not info["backward_count"]:
                step = info = None
            if step is not None:
                window = stuck_window(points, step)
        processes.append({
            "id": pid,
            "status": status,
            "confidence": round(float(p.max()), 3),
            "bottleneck": step,
            "time_stuck": round(float(info["time_spent"]), 2) if info else None,
            "total_time": round(float(row["total_time"]), 2),
            "last_step": round(float(row["final_step"]), 2),
        })
        traces[pid] = {
            "points": [[round(float(t), 3), round(float(s), 3)]
                       for t, s in zip(points["time"], points["step"])],
            "window": window,
            "probabilities": {c: round(float(v), 3) for c, v in zip(classes, p)},
            "backward_moves": int(row["backward_movements"]),
        }
    processes.sort(key=lambda r: (r["status"] == "success", -(r["time_stuck"] or 0)))
    return processes, traces, len(groups) - len(feats)


def summarise(processes, max_steps):
    counts = {k: sum(p["status"] == k for p in processes) for k in LABELS}
    steps = [{"step": s, "delayed": 0, "failed": 0} for s in range(max_steps + 1)]
    for p in processes:
        if p["bottleneck"] is not None and p["bottleneck"] <= max_steps:
            steps[p["bottleneck"]][p["status"]] += 1
    stuck = counts["delayed"] + counts["failed"]
    return {"total": len(processes), "counts": counts, "stuck": stuck,
            "stuck_rate": stuck / len(processes), "steps": steps}


# --------------------------------------------------------------------- forecast

def sample_history(days=60):
    """Simulated daily rates with a weekday pattern, so the forecaster has something to learn."""
    rng = np.random.default_rng()
    weekday = [0.17, 0.14, 0.11, 0.09, 0.08, 0.05, 0.06]  # Monday first
    dates = [Date.today() - timedelta(days=i) for i in range(days - 1, -1, -1)]
    return pd.DataFrame({"date": pd.to_datetime(dates),
                         "stagnation_rate": [rng.binomial(300, weekday[d.weekday()]) / 300 for d in dates]})


def load_history():
    if not HISTORY_PATH.exists():
        return pd.DataFrame({"date": pd.to_datetime([]), "stagnation_rate": pd.Series(dtype=float)})
    return pd.read_csv(HISTORY_PATH, parse_dates=["date"])


def save_history(new):
    merged = pd.concat([load_history(), new], ignore_index=True)
    merged = merged.drop_duplicates("date", keep="last").sort_values("date")
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = HISTORY_PATH.with_suffix(".tmp")
    merged.to_csv(tmp, index=False)
    tmp.replace(HISTORY_PATH)


def forecast(det, history, simulated):
    out = {"simulated": simulated, "days": len(history), "needed": MIN_HISTORY_DAYS,
           "alert_rate": ALERT_RATE, "history": [], "next": None, "check": None, "filled": 0}
    if history.empty:
        return out
    daily = history.set_index("date")["stagnation_rate"].sort_index().asfreq("D")
    out["filled"] = int(daily.isna().sum())  # the lag features need one row per day
    daily = daily.interpolate()
    out["history"] = [[d.strftime("%Y-%m-%d"), round(float(v), 4)] for d, v in daily.tail(28).items()]
    if len(history) < MIN_HISTORY_DAYS:
        return out
    det.train_bottleneck_forecaster(io.StringIO(daily.rename("stagnation_rate").to_csv(index_label="date")))
    df, X, y, _ = det.build_time_series_features(det.history_df)
    held = X.index >= det.forecast_metrics["train_samples"]
    out["check"] = {
        "days": int(held.sum()),
        "model_error": round(float((y[held] - det.forecast_model.predict(X[held])).abs().mean()), 4),
        "average_error": round(float((y[held] - df["stagnation_rate_roll_mean_7"][held]).abs().mean()), 4),
    }
    out["next"] = [[r.date.strftime("%Y-%m-%d"), round(float(r.predicted_stagnation_rate), 4)]
                   for r in det.forecast_bottlenecks_next_7_days().itertuples()]
    return out


# ------------------------------------------------------------------------ state

class Store:
    """What the page is showing. One local user, kept in memory; only the history is saved."""

    def __init__(self):
        self.lock = threading.Lock()
        self.state = None
        self.labelled = None

    def show(self, settings, df=None, name=None, dropped=0, day=None):
        det, model = build_model(settings, self.labelled)
        own = df is not None
        if not own:
            df = det.generate_sample_data(300).drop(columns="label")
            df["process_id"] = (df["process_id"] + 1).astype(str)
        processes, traces, skipped = analyse(det, df)
        summary = summarise(processes, settings["max_steps"])
        if own and day:
            save_history(pd.DataFrame({"date": [pd.Timestamp(day)],
                                       "stagnation_rate": [summary["stuck_rate"]]}))
        self.state = {
            "det": det, "df": df if own else None, "dropped": dropped, "traces": traces,
            "public": {
                "dataset": {"name": name, "sample": not own, "rows": len(df),
                            "dropped_rows": dropped, "skipped_processes": skipped},
                "settings": settings, "model": model, "summary": summary, "processes": processes,
                "forecast": forecast(det, load_history() if own else sample_history(), not own),
            },
        }
        return self.state["public"]

    def current(self):
        with self.lock:
            return self.state["public"] if self.state else self.show(dict(DEFAULTS))

    def refresh_forecast(self):
        """Switch the forecast to the saved history."""
        p = self.state["public"]
        self.state["public"] = {**p, "forecast": forecast(self.state["det"], load_history(), False)}
        return self.state["public"]


DEFAULTS = {"max_steps": 10, "time_threshold": 100.0, "time_unit": "days"}
store = Store()
app = FastAPI(title="Ghazal dashboard", docs_url=None, redoc_url=None)
# Refuse requests that reach this server through another site's name.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])


def guarded(work):
    """Run a change to the store; if it fails, what was showing stays as it was."""
    with store.lock:
        if store.state is None:
            store.show(dict(DEFAULTS))
        labelled = store.labelled
        try:
            return work()
        except HTTPException:
            store.labelled = labelled
            raise
        except (BottleneckDetectorError, ValueError) as e:
            store.labelled = labelled
            raise bad(str(e))


@app.get("/api/state")
def get_state():
    return store.current()


@app.get("/api/process")
def get_process(id: str):
    store.current()
    trace = store.state["traces"].get(id)
    if trace is None:
        raise HTTPException(404, "That process is not in the current log.")
    return trace


@app.post("/api/logs")
def post_log(file: UploadFile = File(...), day: Date = Form(...),
             max_steps: int = Form(10, ge=5, le=30), time_threshold: float = Form(100, gt=0, le=1e9),
             time_unit: str = Form("days", pattern="^(minutes|hours|days)$")):
    def work():
        settings = {"max_steps": max_steps, "time_threshold": time_threshold, "time_unit": time_unit}
        df, dropped = clean_log(read_table(file), max_steps)
        return store.show(settings, df, file.filename, dropped, day)
    return guarded(work)


@app.post("/api/train")
def post_training(file: UploadFile = File(...),
                  max_steps: int = Form(10, ge=5, le=30), time_threshold: float = Form(100, gt=0, le=1e9),
                  time_unit: str = Form("days", pattern="^(minutes|hours|days)$")):
    def work():
        settings = {"max_steps": max_steps, "time_threshold": time_threshold, "time_unit": time_unit}
        shown, name = store.state["df"], store.state["public"]["dataset"]["name"]
        store.labelled, _ = clean_log(read_table(file), max_steps, labelled=True)
        if shown is not None and shown["step"].max() > max_steps + 0.5:
            raise bad(f"The log on screen reaches step {shown['step'].max():g}, so the last step cannot be {max_steps}.")
        return store.show(settings, shown, name, store.state["dropped"])
    return guarded(work)


@app.post("/api/history")
def post_history(file: UploadFile = File(...)):
    def work():
        df = read_table(file)
        require(df, ["date", "stagnation_rate"])
        rows = pd.DataFrame({"date": pd.to_datetime(df["date"], errors="coerce").dt.normalize(),
                             "stagnation_rate": pd.to_numeric(df["stagnation_rate"], errors="coerce")}).dropna()
        if rows.empty:
            raise bad("No usable rows. Each row needs a date and a rate.")
        if not rows["stagnation_rate"].between(0, 1).all():
            raise bad("Rates must be between 0 and 1. For example, 12% is 0.12.")
        if (rows["date"].max() - rows["date"].min()).days > 3660:
            raise bad("The dates span more than ten years. Check the date column.")
        save_history(rows)
        return store.refresh_forecast()
    return guarded(work)


@app.delete("/api/history")
def delete_history():
    def work():
        HISTORY_PATH.unlink(missing_ok=True)
        return store.refresh_forecast()
    return guarded(work)


@app.post("/api/sample")
def post_sample():
    def work():
        store.labelled = None
        return store.show(dict(DEFAULTS))
    return guarded(work)


@app.get("/api/example.csv")
def example():
    df = BottleneckDetector().generate_sample_data(60)
    df["process_id"] += 1
    csv = df[["process_id", "time", "step", "label"]].round(2).to_csv(index=False)
    return Response(csv, media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="ghazal_example.csv"'})


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")

if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    print(f"Ghazal dashboard: http://127.0.0.1:{port}  (press Ctrl+C to stop)", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
