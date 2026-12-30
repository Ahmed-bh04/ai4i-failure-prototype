"""Client tests. No AWS: accepted readings use training rows and made-up scores."""
import csv
import io
import json
import math
from pathlib import Path

import pandas as pd
import pytest
from botocore.exceptions import ClientError

import client
from client import InvalidReading, TestRowsLocked, check_reading, classify, predict, read_scores
from deploy import auto_delete, delete_deployment, redact
from evaluate import choose_threshold, search_thresholds
from preprocessing import load_json, load_raw, row_to_reading, split_data

ROOT = Path(__file__).resolve().parents[1]
PREP = load_json(ROOT / "model" / "preprocessing.json")
META = {"model_version": "v9.9.9-test", "threshold": 0.35}   # made up, to prove the client reads it
INVALID = json.loads((ROOT / "examples" / "invalid_cases.json").read_text(encoding="utf-8"))
VALID = json.loads((ROOT / "examples" / "valid_cases.json").read_text(encoding="utf-8"))
GOOD = VALID[0]["reading"]


class MustNotBeCalled:
    def __getattr__(self, name):
        raise AssertionError(f"AWS was called: {name}")


class FakeRuntime:
    """Returns a made-up score and keeps the request."""
    def __init__(self, reply=b"0.35\n"):
        self.reply, self.requests = reply, []

    def invoke_endpoint(self, **request):
        self.requests.append(request)
        return {"Body": io.BytesIO(self.reply), "ResponseMetadata": {"RequestId": "fake-id", "HTTPStatusCode": 200}}


@pytest.fixture(scope="module")
def training_reading():
    train, _, _ = split_data(load_raw(ROOT / "data" / "ai4i2020.csv"))
    return row_to_reading(train.iloc[0].to_dict())


@pytest.mark.parametrize("case", INVALID, ids=[c["id"] for c in INVALID])
def test_invalid_cases_are_rejected_before_aws(case):
    result = predict(case["reading"], "any", MustNotBeCalled(), PREP, META)
    assert result["accepted"] is False and result["aws_called"] is False
    assert result["error"] == case["expected_message"]
    assert "predicted_class" not in result


@pytest.mark.parametrize("change, message", [
    ({"torque_nm": None}, "Missing field: torque_nm"),
    ({"torque_nm": "   "}, "Missing field: torque_nm"),
    ({"type": ""}, "Missing field: type"),
    ({"type": "l"}, "Type must be L, M or H"),
    ({"type": 1}, "Type must be L, M or H"),
    ({"torque_nm": True}, "torque_nm must be a number"),
    ({"torque_nm": "4_0"}, "torque_nm must be a number"),
    ({"torque_nm": [40]}, "torque_nm must be a number"),
    ({"torque_nm": math.inf}, "torque_nm must be finite"),
    ({"torque_nm": -math.inf}, "torque_nm must be finite"),
    ({"torque_nm": math.nan}, "torque_nm must be finite"),
    ({"torque_nm": "nan"}, "torque_nm must be finite"),
])
def test_other_bad_values(change, message):
    result = predict(GOOD | change, "any", MustNotBeCalled(), PREP, META)
    assert (result["error"], result["aws_called"]) == (message, False)


def test_field_left_out_completely():
    reading = {k: v for k, v in GOOD.items() if k != "torque_nm"}
    assert predict(reading, "any", MustNotBeCalled(), PREP, META)["error"] == "Missing field: torque_nm"


def test_order_of_checks():
    everything_wrong = GOOD | {"tool_wear_min": "", "type": "X", "torque_nm": "inf", "rotational_speed_rpm": "fast"}
    for field, value, message in [(None, None, "Missing field"), ("tool_wear_min", 1, "Type must be"),
                                  ("type", "L", "must be a number"), ("rotational_speed_rpm", 1500, "must be finite")]:
        if field:
            everything_wrong[field] = value
        with pytest.raises(InvalidReading, match=message):
            check_reading(everything_wrong, PREP)


def test_valid_reading_becomes_eight_values_in_the_saved_order():
    """Builds the row for V1 without scoring it."""
    row = client.reading_to_features(check_reading(GOOD, PREP), PREP)
    assert row == [298.1, 308.6, 1527, 40.2, 16, 0, 1, 0]
    reversed_prep = PREP | {"feature_order": PREP["feature_order"][::-1]}
    assert client.reading_to_features(check_reading(GOOD, PREP), reversed_prep) == row[::-1]


def test_accepted_reading(training_reading):
    runtime = FakeRuntime()
    result = predict(training_reading, "ep", runtime, PREP, META)
    assert result["accepted"] and result["aws_called"]
    assert result["model_version"] == META["model_version"]
    assert (result["endpoint_name"], result["request_id"], result["http_status"]) == ("ep", "fake-id", 200)
    sent = runtime.requests[0]
    assert sent["ContentType"] == "text/csv"
    values = [float(v) for v in next(csv.reader([sent["Body"].decode()]))]
    assert values == client.reading_to_features(training_reading, PREP)


def test_score_equal_to_the_threshold_is_class_1(training_reading):
    assert classify(0.35, 0.35) == 1 and classify(0.3499, 0.35) == 0
    assert predict(training_reading, "ep", FakeRuntime(b"0.35"), PREP, META)["predicted_class"] == 1


@pytest.mark.parametrize("body", [b"0.1\n0.5\n0.9\n", b"0.1,0.5,0.9", "0.1\n0.5\n0.9"])
def test_scores_with_line_breaks_or_commas(body):
    assert read_scores(body, 3) == [0.1, 0.5, 0.9]


def test_wrong_number_of_scores_is_an_error():
    with pytest.raises(ValueError, match="expected 2 scores, got 3"):
        read_scores(b"0.1\n0.5\n0.9\n", 2)


@pytest.mark.parametrize("meta", [META, META | {"frozen_at": "2026-12-30 16:00:00"}])
def test_test_rows_are_locked(meta):
    """Before the freeze, or with anything other than a real AWS client, test rows are refused."""
    with pytest.raises(TestRowsLocked):
        predict(GOOD, "ep", MustNotBeCalled(), PREP, meta)


def test_threshold_rule():
    table = pd.DataFrame({"threshold": [0.30, 0.45, 0.55, 0.80], "f2": [0.7, 0.8, 0.8, 0.8]})
    assert choose_threshold(table) == 0.45
    labels, scores = [0, 0, 0, 1, 1], [0.02, 0.10, 0.32, 0.31, 0.90]   # made-up scores
    searched = search_thresholds(labels, scores)
    assert searched["threshold"].tolist() == [round(0.05 * i, 2) for i in range(1, 20)]
    assert choose_threshold(searched) == 0.30


def test_account_details_are_hidden():
    account = "1" * 12
    text = redact(f"Endpoint of account {account} with arn:aws:iam::{account}:role/Name not found")
    assert account not in text and "role/Name" not in text
    assert "my-bucket" not in redact('{"S3Uri": "s3://my-bucket/train/"}')


def test_cleanup_reports_a_model_the_role_may_not_delete(tmp_path):
    name, there = "ai4i-xgb-v1-0-0-1620", {"endpoint", "config", "model"}

    def answer(kind):
        if kind not in there:
            raise ClientError({"Error": {"Code": "ValidationException", "Message": f'Could not find {kind} "{name}".'}}, "Describe")

    class Sm:
        def describe_endpoint(self, EndpointName): answer("endpoint")
        def describe_endpoint_config(self, EndpointConfigName): answer("config")
        def describe_model(self, ModelName): answer("model")
        def delete_endpoint(self, EndpointName): there.remove("endpoint")
        def delete_endpoint_config(self, EndpointConfigName): there.remove("config")
        def delete_model(self, ModelName): raise ClientError({"Error": {"Code": "AccessDeniedException", "Message": "no"}}, "DeleteModel")

    left = delete_deployment(Sm(), name, tmp_path / "log.txt", poll=0)
    assert left == {"endpoints": [], "endpoint_configurations": [], "models": [name]}
    assert "not deleted" in (tmp_path / "log.txt").read_text()


def test_safety_timer_deletes_only_its_own_endpoint():
    deleted = []

    class Sm:
        def delete_endpoint(self, EndpointName):
            deleted.append(EndpointName)

    auto_delete("ai4i-xgb-v1-0-0-1620", "any", 0, make_client=Sm)
    assert deleted == ["ai4i-xgb-v1-0-0-1620"]
    with pytest.raises(ValueError):
        auto_delete("someone-elses-endpoint", "any", 0, make_client=Sm)
