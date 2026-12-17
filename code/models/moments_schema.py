"""Shared schema and I/O helpers for aggregate county-unit moment tables."""

import hashlib
import json
import pandas as pd

FEATURES = {
    "household_income": 10000,
    "home_work": 0.1,
    "service_trades_production": 0.1,
    "no_vehicle": 0.1,
    "age_65": 0.1,
    "density": 1000,
    "outage_pp": 1,
}
KEY = ["physical_event", "event", "county"]
BASE = ["mu", "quadratic", "mean_reference", "E", "chi", "V"]
TARGETS = ["observed", "individual", "mean_odds"]
COLUMNS = ["x", *BASE, *TARGETS]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return pd.read_csv(
        path, dtype={"county": str, "tract": str}, float_precision="round_trip"
    )


def write_json(path, payload):
    path.write_text(
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def cov_name(a, b):
    if COLUMNS.index(a) > COLUMNS.index(b):
        a, b = b, a
    return f"{a}__{b}"
