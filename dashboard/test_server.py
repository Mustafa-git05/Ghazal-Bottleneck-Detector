"""Run from the project folder:  python -m pytest dashboard"""

import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import server

DAY = {"day": "2026-01-05"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "HISTORY_PATH", tmp_path / "history.csv")
    monkeypatch.setattr(server, "store", server.Store())
    return TestClient(server.app)


def send(client, path, df, name="log.csv", **form):
    if name.endswith(".xlsx") and not isinstance(df, bytes):
        buf = io.BytesIO()
        df.to_excel(buf, index=False)
        raw = buf.getvalue()
    else:
        raw = df if isinstance(df, bytes) else df.to_csv(index=False).encode()
    return client.post(path, files={"file": (name, raw)}, data=form)


def healthy(pid):
    return pd.DataFrame({"process_id": pid, "time": np.linspace(0, 60, 11), "step": range(11)})


def stuck(pid, step=4):
    t = np.linspace(0, 110, 14)
    return pd.DataFrame({"process_id": pid, "time": t, "step": np.minimum(t / 30 * step, step)})


def log():
    return pd.concat([healthy(f"P-{i}") for i in range(8)] + [stuck("LATE-1"), stuck("LATE-2", 6)])


def test_sample_numbers_agree(client):
    s = client.get("/api/state").json()
    assert s["dataset"]["sample"] and s["summary"]["total"] == 300 == len(s["processes"])
    assert sum(s["summary"]["counts"].values()) == 300
    assert sum(x["delayed"] + x["failed"] for x in s["summary"]["steps"]) == sum(p["bottleneck"] is not None for p in s["processes"])
    assert all(p["bottleneck"] is None for p in s["processes"] if p["status"] == "success")
    assert len(s["forecast"]["next"]) == 7


@pytest.mark.parametrize("name", ["log.csv", "log.xlsx"])
def test_upload_finds_the_stuck_step(client, name):
    r = send(client, "/api/logs", log(), name, **DAY)
    assert r.status_code == 200, r.text
    s = r.json()
    found = {p["id"]: p["bottleneck"] for p in s["processes"] if p["status"] != "success"}
    assert found == {"LATE-1": 4, "LATE-2": 6}
    assert s["summary"]["stuck_rate"] == 0.2 and s["forecast"]["history"] == [["2026-01-05", 0.2]]
    trace = client.get("/api/process", params={"id": "LATE-1"}).json()
    assert len(trace["points"]) == 14 and trace["window"][1] == 110


def test_same_date_replaces_history(client):
    send(client, "/api/logs", log(), **DAY)
    s = send(client, "/api/logs", healthy("A"), **DAY).json()
    assert s["forecast"]["history"] == [["2026-01-05", 0.0]] and s["summary"]["stuck"] == 0


def test_messy_rows_are_left_out_and_counted(client):
    raw = b" Process_ID ,TIME,step\n007,0,0\n007,5,1\n007,oops,2\n,3,1\nsolo,1,1\n<b>x</b>,0,0\n<b>x</b>,9,3\n"
    s = send(client, "/api/logs", raw, **DAY).json()
    assert s["dataset"]["dropped_rows"] == 2 and s["dataset"]["skipped_processes"] == 1
    assert {p["id"] for p in s["processes"]} == {"007", "<b>x</b>"}


@pytest.mark.parametrize("raw,name,message", [
    (b"", "a.csv", "empty"),
    (b"a,b\n1,2\n", "a.csv", "Missing columns: process_id, time, step"),
    (b"x", "a.txt", ".csv or .xlsx"),
    (b"not a workbook", "a.xlsx", "could not be read"),
    (b"process_id,time,step\n1,0,0\n1,5,14\n", "a.csv", "reaches step 14"),
    (b"process_id,time,step\n1,0,-2\n1,5,1\n", "a.csv", "negative"),
    (b"process_id,time,step\n1,x,y\n", "a.csv", "No usable rows"),
])
def test_bad_files_explain_themselves_and_change_nothing(client, raw, name, message):
    before = client.get("/api/state").json()
    r = send(client, "/api/logs", raw, name, **DAY)
    assert r.status_code == 422 and message in r.json()["detail"]
    assert client.get("/api/state").json() == before
    assert not server.HISTORY_PATH.exists()


def test_training_on_a_file(client):
    labelled = server.BottleneckDetector().generate_sample_data(200)
    s = send(client, "/api/train", labelled).json()
    assert s["model"]["source"] == "file" and s["model"]["processes"] == 200
    # the learned model stays in use for the next log
    assert send(client, "/api/logs", log(), **DAY).json()["model"]["source"] == "file"
    assert client.post("/api/sample").json()["model"]["source"] == "sample"


def test_training_can_change_the_number_of_steps(client):
    six = server.BottleneckDetector(max_steps=6).generate_sample_data(60)
    s = send(client, "/api/train", six, max_steps=6).json()
    assert s["settings"]["max_steps"] == 6 and len(s["summary"]["steps"]) == 7
    send(client, "/api/logs", log(), max_steps=10, **DAY)
    r = send(client, "/api/train", six, max_steps=6)
    assert r.status_code == 422 and "log on screen reaches step 10" in r.json()["detail"]


def test_failed_training_keeps_the_old_model(client):
    few = pd.concat([healthy("a").assign(label="success"), stuck("b").assign(label="failed")])
    assert "10 processes" in send(client, "/api/train", few).json()["detail"]
    assert send(client, "/api/logs", log(), **DAY).json()["model"]["source"] == "sample"
    r = send(client, "/api/train", healthy("a").assign(label="great"))
    assert "Found: great" in r.json()["detail"]


def test_history_file_unlocks_the_forecast(client):
    send(client, "/api/logs", log(), **DAY)
    days = pd.date_range("2026-01-06", periods=40)
    hist = pd.DataFrame({"date": days, "stagnation_rate": 0.1}).drop(index=[5, 6])
    f = send(client, "/api/history", hist).json()["forecast"]
    assert f["days"] == 39 and f["filled"] == 2 and not f["simulated"]
    assert f["next"][0][0] == "2026-02-15" and len(f["next"]) == 7
    assert "between 0 and 1" in send(client, "/api/history", hist.assign(stagnation_rate=12)).json()["detail"]
    assert client.delete("/api/history").json()["forecast"]["days"] == 0


@pytest.mark.parametrize("days,ready", [(13, False), (14, True)])
def test_minimum_history(client, days, ready):
    hist = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=days), "stagnation_rate": 0.1})
    f = send(client, "/api/history", hist).json()["forecast"]
    assert (f["next"] is not None) == ready


def test_forecaster_does_not_see_the_day_it_predicts():
    y = np.random.default_rng(0).uniform(0.05, 0.25, 30)
    h = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=30), "stagnation_rate": y})
    _, X, _, _ = server.Detector().build_time_series_features(h)
    assert np.isclose(X["stagnation_rate_roll_mean_3"].iloc[0], y[4:7].mean())
    assert np.isclose(X["stagnation_rate_roll_mean_7"].iloc[0], y[:7].mean())


def test_other_hosts_are_refused(client):
    assert client.get("/api/state", headers={"host": "evil.example"}).status_code == 400
