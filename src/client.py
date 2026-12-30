"""Inference client: raw readings in, predicted class and model version out.

Steps: check the reading, apply the saved preprocessing, send the values in the
saved order, apply the saved threshold. A bad reading is rejected here, before
any AWS call. The feature order, allowed Types, threshold and version all come
from model/preprocessing.json and model/model_metadata.json.

Example:
  python src/client.py --endpoint <endpoint-name> --region <region> --case V1
  python src/client.py --endpoint <endpoint-name> --region <region> \
      --reading '{"type": "L", "air_temperature_k": 298.1, "process_temperature_k": 308.6,
                  "rotational_speed_rpm": 1527, "torque_nm": 40.2, "tool_wear_min": 16}'
"""
import argparse
import csv
import json
import math
import os
from functools import lru_cache
from pathlib import Path

if __package__:
    from .preprocessing import load_json, reading_to_features
else:
    from preprocessing import load_json, reading_to_features

ROOT = Path(__file__).resolve().parents[1]
TEST_INPUTS = Path(os.environ.get("AI4I_TEST_INPUTS", ROOT / "data" / "test_inputs.csv"))
SCORE_MEANING = ("a score from 0 to 1; higher means the reading looks more like past failures. "
                 "It describes this record and is not a forecast.")


class InvalidReading(ValueError):
    """The reading was rejected by the client."""


class TestRowsLocked(RuntimeError):
    """Test rows may be scored only after the threshold is frozen, on the real endpoint."""
    __test__ = False   # not a pytest class


# ---------- 1. check ----------
def check_reading(reading, prep):
    """Return a clean reading or raise InvalidReading. Order: missing, Type, number, finite."""
    fields = ["type"] + prep["numeric_features"]
    for name in fields:
        value = reading.get(name)
        if value is None or (isinstance(value, str) and not value.strip()):
            raise InvalidReading(f"Missing field: {name}")
    allowed = prep["allowed_types"]
    if reading["type"] not in allowed:
        names = allowed[0] if len(allowed) == 1 else ", ".join(_display(allowed)[:-1]) + " or " + _display(allowed)[-1]
        raise InvalidReading(f"Type must be {names}")
    clean = {"type": reading["type"]}
    for name in prep["numeric_features"]:
        clean[name] = _to_number(name, reading[name])
    for name in prep["numeric_features"]:
        if not math.isfinite(clean[name]):
            raise InvalidReading(f"{name} must be finite")
    return clean


def _display(types):
    """L, M, H is the order used in the brief; any other Type follows alphabetically."""
    return sorted(types, key=lambda t: ("LMH".find(t) if t in "LMH" else 99, t))


def _to_number(name, value):
    if isinstance(value, bool) or (isinstance(value, str) and "_" in value):
        raise InvalidReading(f"{name} must be a number")
    try:
        return float(value)
    except (TypeError, ValueError):
        raise InvalidReading(f"{name} must be a number") from None


# ---------- 2. send ----------
def to_csv(rows):
    return "\n".join(",".join(repr(float(v)) for v in row) for row in rows)


def read_scores(body, expected_rows):
    """The container may separate scores with line breaks or with commas."""
    text = body.decode("utf-8") if isinstance(body, bytes) else body
    scores = [float(v) for v in text.replace(",", "\n").split()]
    if len(scores) != expected_rows:
        raise ValueError(f"expected {expected_rows} scores, got {len(scores)}")
    return scores


@lru_cache(maxsize=1)
def _test_rows():
    if not TEST_INPUTS.exists():
        return frozenset()
    with open(TEST_INPUTS, newline="") as f:
        return frozenset(tuple(float(v) for v in row) for row in csv.reader(f))


def is_real_aws_client(runtime):
    from botocore.client import BaseClient
    return isinstance(runtime, BaseClient)


def guard_test_rows(rows, meta, runtime):
    """Stop if a test row is about to be scored before the freeze or outside the real AWS run."""
    if meta.get("frozen_at") and is_real_aws_client(runtime):
        return
    if any(tuple(float(v) for v in row) in _test_rows() for row in rows):
        raise TestRowsLocked("Test rows are locked until model_metadata.json has frozen_at "
                             "and the request goes to the real endpoint.")


def invoke(rows, endpoint_name, runtime, meta):
    """Send feature rows in one request. Returns scores, request ID and HTTP status."""
    guard_test_rows(rows, meta, runtime)
    reply = runtime.invoke_endpoint(EndpointName=endpoint_name, ContentType="text/csv",
                                    Accept="text/csv", Body=to_csv(rows).encode("utf-8"))
    http = reply["ResponseMetadata"]
    return read_scores(reply["Body"].read(), len(rows)), http["RequestId"], http["HTTPStatusCode"]


# ---------- 3. decide ----------
def classify(score, threshold):
    return int(score >= threshold)


def predict(reading, endpoint_name, runtime, prep, meta):
    """The full path for one raw reading."""
    result = {"accepted": False, "aws_called": False, "model_version": meta["model_version"]}
    try:
        clean = check_reading(reading, prep)
    except InvalidReading as error:
        return result | {"error": str(error), "checked_by": "client, before any AWS call"}
    scores, request_id, status = invoke([reading_to_features(clean, prep)], endpoint_name, runtime, meta)
    return result | {
        "accepted": True,
        "aws_called": True,
        "predicted_class": classify(scores[0], meta["threshold"]),
        "score": scores[0],
        "score_meaning": SCORE_MEANING,
        "threshold": meta["threshold"],
        "endpoint_name": endpoint_name,
        "request_id": request_id,
        "http_status": status,
    }


def main():
    parser = argparse.ArgumentParser(description="Classify one equipment reading with the deployed model.")
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--region", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--reading", help="one reading as JSON")
    source.add_argument("--case", help="a case ID from the examples folder, such as V1 or N1")
    args = parser.parse_args()
    if args.case:
        cases = [c for name in ("valid_cases.json", "invalid_cases.json")
                 for c in json.loads((ROOT / "examples" / name).read_text(encoding="utf-8"))]
        reading = next(c["reading"] for c in cases if c["id"] == args.case)
    else:
        reading = json.loads(args.reading)
    import boto3
    result = predict(reading, args.endpoint, boto3.client("sagemaker-runtime", region_name=args.region),
                     load_json(ROOT / "model" / "preprocessing.json"),
                     load_json(ROOT / "model" / "model_metadata.json"))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
