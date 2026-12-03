"""Check feature semantics, stable schema, and batch/single consistency."""

from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
import pytest

from src import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, SENSOR_NAMES
from src.features import (
    FEATURE_COLUMNS, NUMERIC_FEATURE_COLUMNS, PERMISSION_FEATURE_COLUMNS,
    SENSOR_FEATURE_COLUMNS, TIME_FEATURE_COLUMNS, UA_FEATURE_COLUMNS,
    extract_batch, extract_features,
)
from src.validation import validate_record


@pytest.fixture
def raw_record():
    return {
        **{column: 1 for column in NUMERIC_COLUMNS},
        "session_id": "feature_test", "account_id": "account_test", "label": 1,
        "event_ts": "2026-09-07T06:15:00Z",  # Monday, UTC hour 6.
        "sensor_payload": json.dumps({
            "gyro": {"mean": -0.71, "var": 0.8, "n": 26},
            "accel": {"mean": 0.5, "var": 0.4, "n": 10},
        }),
        "granted_permissions": "camera;loc.fine",
        "client_ua": "GCApp/4.2.1 (os_a; build=stable)",
        "connection_type": "wifi", "os_family": "os_a", "app_build_channel": "stable",
        "hour_of_day": 12, "noise_a": -2.5,
    }


def features(raw):
    return extract_features(validate_record(raw))


def test_fixed_schema_and_no_ids_target_or_raw_fields(raw_record):
    output = features(raw_record)
    assert tuple(output) == FEATURE_COLUMNS
    assert len(output) == len(set(FEATURE_COLUMNS)) == 71
    assert len(NUMERIC_FEATURE_COLUMNS) == 68
    assert tuple(output)[-3:] == CATEGORICAL_COLUMNS
    assert not {"session_id", "account_id", "label", "sensor_payload", "client_ua", "hour_of_day"} & output.keys()
    assert all(isinstance(output[column], float) for column in NUMERIC_FEATURE_COLUMNS)


def test_sensor_values_presence_count_and_aggregate(raw_record):
    output = features(raw_record)
    assert output["sensor_count"] == 2
    assert output["sensor_gyro_present"] == 1
    assert output["sensor_gyro_mean"] == -0.71
    assert output["sensor_gyro_var"] == 0.8
    assert output["sensor_gyro_n"] == 26
    assert output["sensor_baro_present"] == 0
    assert math.isnan(output["sensor_baro_var"])
    assert output["sensor_var_mean"] == pytest.approx(0.6)


def test_invalid_json_keeps_all_sensor_features_unknown(raw_record):
    raw_record["sensor_payload"] = '{"gyro":'
    output = features(raw_record)
    assert all(math.isnan(output[column]) for column in SENSOR_FEATURE_COLUMNS)
    assert output["handshake_ms"] == 1


def test_empty_valid_payload_means_no_known_sensors(raw_record):
    raw_record["sensor_payload"] = "{}"
    output = features(raw_record)
    assert output["sensor_count"] == 0
    assert all(output[f"sensor_{sensor}_present"] == 0 for sensor in SENSOR_NAMES)
    assert math.isnan(output["sensor_var_mean"])


def test_aggregate_uses_only_valid_variances(raw_record):
    raw_record["sensor_payload"] = '{"gyro":{"mean":0,"var":-1,"n":2},"accel":{"mean":0,"var":0.4,"n":3}}'
    output = features(raw_record)
    assert math.isnan(output["sensor_gyro_var"])
    assert output["sensor_gyro_present"] == 1
    assert output["sensor_var_mean"] == 0.4


def test_permissions_are_counted_once(raw_record):
    raw_record["granted_permissions"] = "camera; CAMERA ;loc.fine"
    output = features(raw_record)
    assert output["permission_count"] == 2
    assert output["permission_has_camera"] == 1
    assert output["permission_has_loc_fine"] == 1
    assert output["permission_has_sms"] == 0


@pytest.mark.parametrize("raw,expected_count", [("", 0), (None, None)])
def test_empty_and_unknown_permissions_are_distinct(raw_record, raw, expected_count):
    raw_record["granted_permissions"] = raw
    output = features(raw_record)
    if expected_count is None:
        assert all(math.isnan(output[column]) for column in PERMISSION_FEATURE_COLUMNS)
    else:
        assert all(output[column] == 0 for column in PERMISSION_FEATURE_COLUMNS)


@pytest.mark.parametrize("ua", [
    "GCApp/4.2.1 (os_a; build=stable)",
    "gcapp-4.2.1-STABLE os_a", "OS_A GCApp v4.2.1 [stable]",
])
def test_ua_formats_produce_identical_versions(raw_record, ua):
    raw_record["client_ua"] = ua
    output = features(raw_record)
    assert [output[column] for column in UA_FEATURE_COLUMNS] == [4, 2, 1]


def test_unknown_ua_leaves_version_missing(raw_record):
    raw_record["client_ua"] = "new client"
    output = features(raw_record)
    assert all(math.isnan(output[column]) for column in UA_FEATURE_COLUMNS)


def test_oversized_ua_version_never_reaches_float_conversion(raw_record):
    raw_record["client_ua"] = f"GCApp/{'9' * 5000}.2.1 (os_a; build=stable)"
    output = features(raw_record)
    assert all(math.isnan(output[column]) for column in UA_FEATURE_COLUMNS)
    assert output["os_family"] == "os_a"


def test_temporal_encoding_uses_utc_and_keeps_supplied_hour_separate(raw_record):
    # The same instant as the fixture, expressed with a different offset.
    raw_record["event_ts"] = "2026-09-07T13:15:00+07:00"
    output = features(raw_record)
    assert output["utc_hour_sin"] == pytest.approx(1)
    assert output["utc_hour_cos"] == pytest.approx(0, abs=1e-12)
    assert output["weekday_sin"] == pytest.approx(0)
    assert output["weekday_cos"] == pytest.approx(1)
    assert output["hour_of_day_sin"] == pytest.approx(0, abs=1e-12)
    assert output["hour_of_day_cos"] == pytest.approx(-1)


def test_hour_encoding_wraps_at_midnight(raw_record):
    raw_record["hour_of_day"] = 23
    late = features(raw_record)
    raw_record["hour_of_day"] = 0
    midnight = features(raw_record)
    distance = math.hypot(late["hour_of_day_sin"] - midnight["hour_of_day_sin"],
                          late["hour_of_day_cos"] - midnight["hour_of_day_cos"])
    assert distance < 0.3


def test_missing_timestamp_preserves_supplied_hour(raw_record):
    raw_record["event_ts"] = None
    output = features(raw_record)
    assert all(math.isnan(output[column]) for column in TIME_FEATURE_COLUMNS)
    assert math.isfinite(output["hour_of_day_cos"])


def test_invalid_supplied_hour_preserves_timestamp(raw_record):
    raw_record["hour_of_day"] = "-"
    output = features(raw_record)
    assert math.isnan(output["hour_of_day_sin"]) and math.isnan(output["hour_of_day_cos"])
    assert output["utc_hour_sin"] == pytest.approx(1)


def test_missing_numeric_is_not_imputed_and_noise_is_retained(raw_record):
    raw_record["retry_count"] = "-"
    raw_record["battery_level"] = None
    output = features(raw_record)
    assert math.isnan(output["retry_count"]) and math.isnan(output["battery_level"])
    assert output["noise_a"] == -2.5


def test_missing_categories_are_nan_and_unknown_values_are_preserved(raw_record):
    raw_record["connection_type"] = "satellite"
    raw_record["os_family"] = None
    output = features(raw_record)
    assert output["connection_type"] == "satellite"
    assert math.isnan(output["os_family"])


def test_extraction_does_not_reparse_or_mutate_validated_data(raw_record, monkeypatch):
    original = deepcopy(raw_record)
    result = validate_record(raw_record)
    snapshot = deepcopy(result.record)

    def fail(*args, **kwargs):
        raise AssertionError("Extraction must not parse raw input")

    monkeypatch.setattr("src.validation.parse_sensor_payload", fail)
    monkeypatch.setattr("src.validation.parse_timestamp", fail)
    monkeypatch.setattr("src.validation.parse_numeric", fail)
    first = extract_batch([result])
    second = extract_batch([result])
    assert_frame_equal(first, second)
    assert result.record == snapshot and raw_record == original


def test_ids_and_labels_do_not_change_features(raw_record):
    first = extract_batch([validate_record(raw_record)])
    raw_record.update(session_id="another_session", account_id="another_account", label=0)
    assert_frame_equal(first, extract_batch([validate_record(raw_record)]))


def test_rejected_input_is_not_silently_dropped(raw_record):
    accepted = validate_record(raw_record)
    raw_record["session_id"] = None
    rejected = validate_record(raw_record)
    with pytest.raises(ValueError, match="rejected"):
        extract_features(rejected)
    with pytest.raises(ValueError, match="rejected"):
        extract_batch([accepted, rejected, accepted])


def test_raw_input_must_be_validated_first(raw_record):
    with pytest.raises(TypeError, match="ValidationResult"):
        extract_features(raw_record)


def test_empty_batch_keeps_schema_and_numeric_dtypes():
    frame = extract_batch([])
    assert frame.shape == (0, 71) and tuple(frame.columns) == FEATURE_COLUMNS
    assert all(pd.api.types.is_float_dtype(frame[column]) for column in NUMERIC_FEATURE_COLUMNS)


def test_single_and_batch_agree_including_missing_values_and_order(raw_record):
    other = deepcopy(raw_record)
    other.update(sensor_payload="broken", battery_level=None, retry_count="-", connection_type="satellite")
    results = [validate_record(raw_record), validate_record(other)]
    batch = extract_batch(iter(results))
    singles = pd.concat([extract_batch([result]) for result in results], ignore_index=True)
    assert_frame_equal(batch, singles)
    assert batch.loc[0, "sensor_count"] == 2 and math.isnan(batch.loc[1, "sensor_count"])


@pytest.mark.parametrize("filename,rows", [("sessions_train.csv", 15368), ("stream_sessions.csv", 4430)])
def test_complete_assignment_data_has_stable_feature_schema(filename, rows):
    source = pd.read_csv(
        Path(__file__).resolve().parents[1] / filename,
        dtype=str, keep_default_na=False,
    )
    results = [validate_record(record) for record in source.to_dict("records")]
    assert all(result.can_score for result in results)
    batch = extract_batch(results)
    assert batch.shape == (rows, 71) and tuple(batch.columns) == FEATURE_COLUMNS
    assert not np.isinf(batch.loc[:, NUMERIC_FEATURE_COLUMNS].to_numpy()).any()
    if filename == "stream_sessions.csv":
        assert batch["sensor_count"].isna().sum() == 2
        assert batch["utc_hour_sin"].isna().sum() == 2
        assert batch["retry_count"].isna().sum() == 2
        assert batch["handshake_ms"].isna().sum() == 2
