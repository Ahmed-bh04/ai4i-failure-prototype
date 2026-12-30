"""Data split and feature preparation.

fit_preprocessing() is called once, on the training rows. The saved result
(model/preprocessing.json) is then reused for validation, test and inference.
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
TARGET = "Machine failure"
RECORD_ID = "UDI"
LEFT_OUT = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]

# column in the file -> (name used in the code, unit)
NUMERIC = {
    "Air temperature [K]": ("air_temperature_k", "K"),
    "Process temperature [K]": ("process_temperature_k", "K"),
    "Rotational speed [rpm]": ("rotational_speed_rpm", "rpm"),
    "Torque [Nm]": ("torque_nm", "Nm"),
    "Tool wear [min]": ("tool_wear_min", "min"),
}


def load_raw(path):
    return pd.read_csv(path, encoding="utf-8-sig")


def split_data(df):
    """70/15/15, stratified on the target. The file's row order is not changed first."""
    train, rest = train_test_split(df, test_size=0.30, random_state=SEED, stratify=df[TARGET])
    validation, test = train_test_split(rest, test_size=0.50, random_state=SEED, stratify=rest[TARGET])
    return train, validation, test


def fit_preprocessing(train):
    """Learn the allowed Types from the training rows and fix the feature order."""
    types = sorted(train["Type"].unique().tolist())
    numeric = [name for name, _ in NUMERIC.values()]
    return {
        "fitted_on": f"{len(train)} training rows",
        "numeric_features": numeric,
        "units": dict(NUMERIC.values()),
        "allowed_types": types,
        "type_encoding": "one-hot",
        "scaling": "none",
        "feature_order": numeric + [f"type_{t}" for t in types],
        "source_columns": {name: column for column, (name, _) in NUMERIC.items()} | {"type": "Type"},
        "left_out_columns": LEFT_OUT,
        "target": TARGET,
    }


def row_to_reading(row):
    """One row of the original file -> the raw reading a technician would enter."""
    reading = {"type": row["Type"]}
    for column, (name, _) in NUMERIC.items():
        reading[name] = float(row[column])
    return reading


def reading_to_features(reading, prep):
    """One checked reading -> the values in the saved feature order."""
    values = {name: float(reading[name]) for name in prep["numeric_features"]}
    for t in prep["allowed_types"]:
        values[f"type_{t}"] = 1.0 if reading["type"] == t else 0.0
    return [values[name] for name in prep["feature_order"]]


def transform(df, prep):
    """Many rows of the original file -> a table in the saved feature order."""
    unknown = set(df["Type"]) - set(prep["allowed_types"])
    if unknown:
        raise ValueError(f"Types not seen in training: {sorted(unknown)}")
    rows = [reading_to_features(row_to_reading(row), prep) for row in df.to_dict("records")]
    return pd.DataFrame(rows, columns=prep["feature_order"], index=df.index)


def save_json(data, path):
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
