"""Preprocessing tests. No model and no AWS."""
import json
from pathlib import Path

import pytest

from preprocessing import (LEFT_OUT, RECORD_ID, TARGET, fit_preprocessing, load_json, load_raw, reading_to_features,
                           row_to_reading, split_data, transform)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def parts():
    return split_data(load_raw(ROOT / "data" / "ai4i2020.csv"))


def test_split_sizes_and_failures(parts):
    assert [(len(p), int(p[TARGET].sum())) for p in parts] == [(7000, 237), (1500, 51), (1500, 51)]


def test_no_record_is_in_two_splits(parts):
    train, validation, test = (set(p[RECORD_ID]) for p in parts)
    assert not (train & validation or train & test or validation & test)


def test_saved_preprocessing_matches_a_fresh_fit_on_training_rows(parts):
    assert fit_preprocessing(parts[0]) == load_json(ROOT / "model" / "preprocessing.json")


def test_allowed_types_come_from_the_rows_given_to_fit(parts):
    only_l_and_m = parts[0][parts[0]["Type"] != "H"]
    prep = fit_preprocessing(only_l_and_m)
    assert prep["allowed_types"] == ["L", "M"]
    assert "type_H" not in prep["feature_order"]
    with pytest.raises(ValueError, match="not seen in training"):
        transform(parts[1], prep)


def test_eight_features_without_target_or_left_out_columns():
    prep = load_json(ROOT / "model" / "preprocessing.json")
    assert len(prep["feature_order"]) == 8
    assert not set(prep["source_columns"].values()) & set(LEFT_OUT + [TARGET])


def test_one_reading_and_a_table_give_the_same_values(parts):
    prep = load_json(ROOT / "model" / "preprocessing.json")
    rows = parts[0].head(20)
    table = transform(rows, prep).values.tolist()
    assert table == [reading_to_features(row_to_reading(r), prep) for r in rows.to_dict("records")]


def test_six_valid_cases_are_test_records(parts):
    cases = json.loads((ROOT / "examples" / "valid_cases.json").read_text(encoding="utf-8"))
    by_id = {r[RECORD_ID]: r for r in parts[2].to_dict("records")}
    assert [c["record_id"] for c in cases] == [8, 10, 12, 243, 1493, 2865]
    for case in cases:
        assert row_to_reading(by_id[case["record_id"]]) == case["reading"]
        assert by_id[case["record_id"]][TARGET] == case["dataset_label"]
