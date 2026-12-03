"""Behavioral checks for recoverable records and shared parsing rules."""

from copy import deepcopy
import csv
from datetime import datetime, timezone
from io import StringIO
import json
import math
from pathlib import Path

import pandas as pd
import pytest

from src import NUMERIC_COLUMNS
from src.validation import parse_numeric, parse_sensor_payload, parse_timestamp, validate_record


@pytest.fixture
def record():
    return {
        **{column: 1 for column in NUMERIC_COLUMNS},
        "session_id": "test_session", "account_id": "test_account", "label": 1,
        "event_ts": "2026-09-01T05:30:00Z",
        "sensor_payload": json.dumps({"gyro": {"mean": -0.71, "var": 0.82, "n": 26}}),
        "granted_permissions": "camera;loc.fine",
        "client_ua": "GCApp/4.2.1 (os_a; build=stable)",
        "connection_type": "wifi", "os_family": "os_a", "app_build_channel": "stable",
    }


def test_valid_record_is_parsed_without_mutation(record):
    original = deepcopy(record)
    result = validate_record(record)
    assert result.can_score and not result.issues
    assert result.record.sensors["gyro"] == {"mean": -0.71, "var": 0.82, "n": 26.0}
    assert result.record.ua_version == (4, 2, 1)
    assert result.record.permissions == ("camera", "loc.fine")
    assert record == original
    assert "label" not in vars(result.record) and "account_id" not in vars(result.record)


def test_absent_sensor_is_distinct_from_invalid_payload():
    valid, valid_issues = parse_sensor_payload('{"accel":{"mean":0,"var":1,"n":5}}')
    invalid, invalid_issues = parse_sensor_payload('{"gyro":')
    empty, _ = parse_sensor_payload('{}')
    assert "gyro" not in valid and not valid_issues
    assert empty == {}
    assert invalid is None and invalid_issues[0].code == "invalid_json"


@pytest.mark.parametrize("payload", ['[]', 'null', '42', '{"gyro":NaN}'])
def test_unusable_sensor_payload_recovers(record, payload):
    record["sensor_payload"] = payload
    result = validate_record(record)
    assert result.can_score and result.record.sensors is None
    assert any(issue.column == "sensor_payload" and issue.should_warn for issue in result.issues)


def test_bad_sensor_statistic_preserves_other_values():
    sensors, issues = parse_sensor_payload('{"gyro":{"mean":0.5,"var":-1,"n":2.5}}')
    assert sensors["gyro"]["mean"] == 0.5
    assert math.isnan(sensors["gyro"]["var"]) and math.isnan(sensors["gyro"]["n"])
    assert len(issues) == 2


def test_wrong_sensor_structure_and_missing_keys_are_reported():
    sensors, issues = parse_sensor_payload('{"gyro":[],"accel":{"mean":0}}')
    assert all(math.isnan(value) for value in sensors["gyro"].values())
    assert sensors["accel"]["mean"] == 0
    assert len(issues) == 3


def test_unknown_sensor_and_extra_keys_are_compatibility_issues():
    sensors, issues = parse_sensor_payload('{"new_sensor":{},"gyro":{"mean":0,"var":1,"n":2,"extra":3}}')
    assert set(sensors) == {"gyro"}
    assert len(issues) == 2
    assert all(issue.category == "compatibility_warning" for issue in issues)


@pytest.mark.parametrize("value", [None, float("nan"), pd.NA, "", "  ", "N/A"])
@pytest.mark.parametrize("column", ["battery_level", "sensor_consistency"])
def test_expected_missing_values_do_not_warn(value, column):
    parsed, issues = parse_numeric(value, column)
    assert math.isnan(parsed)
    assert issues[0].category == "expected_missing" and not issues[0].should_warn


@pytest.mark.parametrize("column,value", [
    ("retry_count", "-"), ("retry_count", -1), ("retry_count", 1.5),
    ("retry_count", True), ("handshake_ms", float("inf")),
    ("battery_level", 1.1), ("hour_of_day", 24), ("hour_of_day", 2.5),
])
def test_invalid_numeric_becomes_missing_with_warning(column, value):
    parsed, issues = parse_numeric(value, column)
    assert math.isnan(parsed)
    assert issues[0].category == "malformed" and issues[0].should_warn


def test_numeric_strings_and_negative_noise_are_valid():
    assert parse_numeric("3", "retry_count") == (3.0, ())
    assert parse_numeric(-5.2, "noise_a") == (-5.2, ())
    assert parse_numeric(9000, "handshake_ms") == (9000.0, ())


@pytest.mark.parametrize("missing", [None, "N/A"])
def test_missing_handshake_is_unexpected_but_recoverable(record, missing):
    record["handshake_ms"] = missing
    result = validate_record(record)
    assert result.can_score and math.isnan(result.record.numeric["handshake_ms"])
    issue = next(issue for issue in result.issues if issue.column == "handshake_ms")
    assert issue.category == "unexpected_missing" and issue.should_warn


@pytest.mark.parametrize("value", [None, "", "bad timestamp", "2026-09-01T05:30:00"])
def test_bad_timestamp_becomes_missing(record, value):
    record["event_ts"] = value
    result = validate_record(record)
    assert result.can_score and result.record.timestamp is None
    assert any(issue.column == "event_ts" and issue.category == "malformed" for issue in result.issues)


def test_timestamp_is_normalized_to_utc():
    parsed, issues = parse_timestamp("2026-09-01T12:30:00+07:00")
    assert parsed == datetime(2026, 9, 1, 5, 30, tzinfo=timezone.utc) and not issues


@pytest.mark.parametrize("value", [None, "", "  ", float("nan"), 123])
def test_missing_or_unusable_session_id_rejects(record, value):
    record["session_id"] = value
    result = validate_record(record)
    assert not result.can_score and result.record is None
    assert result.issues[0].column == "session_id"


def test_non_mapping_is_rejected():
    assert not validate_record(None).can_score


def test_unknown_category_is_preserved_for_fitted_encoder(record):
    record["connection_type"] = " New_Network "
    result = validate_record(record)
    assert result.can_score
    assert result.record.categorical["connection_type"] == "new_network"
    assert not any(issue.column == "connection_type" for issue in result.issues)


def test_permissions_are_normalized_and_deduplicated(record):
    record["granted_permissions"] = " CAMERA ;camera;loc.fine"
    result = validate_record(record)
    assert result.record.permissions == ("camera", "loc.fine")
    assert any(issue.code == "duplicate_permissions" for issue in result.issues)


def test_empty_permissions_differ_from_missing_permissions(record):
    record["granted_permissions"] = ""
    assert validate_record(record).record.permissions == ()
    record["granted_permissions"] = None
    result = validate_record(record)
    assert result.can_score and result.record.permissions is None
    assert any(issue.column == "granted_permissions" for issue in result.issues)


@pytest.mark.parametrize("ua", [
    "GCApp/4.2.1 (os_a; build=stable)",
    "gcapp-4.2.1-STABLE os_a",
    "OS_A GCApp v4.2.1 [stable]",
])
def test_three_ua_formats_share_parsed_attributes(record, ua):
    record["client_ua"] = ua
    result = validate_record(record)
    assert result.record.ua_version == (4, 2, 1)
    assert result.record.ua_os == "os_a" and result.record.ua_build == "stable"
    assert not any(issue.column == "client_ua" for issue in result.issues)


def test_bad_ua_recovers_with_missing_version(record):
    record["client_ua"] = "unknown client"
    result = validate_record(record)
    assert result.can_score and result.record.ua_version is None
    assert any(issue.code == "unrecognized_ua" for issue in result.issues)


@pytest.mark.parametrize("version", [
    f"{'9' * 5000}.2.1", "1.1234567.2", "1.2.1234567",
])
def test_oversized_ua_version_is_recoverable(record, version):
    record["client_ua"] = f"GCApp/{version} (os_a; build=stable)"
    result = validate_record(record)
    assert result.can_score and result.record.ua_version is None
    assert result.record.ua_os == "os_a" and result.record.ua_build == "stable"
    assert any(issue.code == "invalid_ua_version" and issue.should_warn for issue in result.issues)


def test_six_digit_version_components_are_allowed(record):
    record["client_ua"] = "GCApp/999999.999999.999999 (os_a; build=stable)"
    result = validate_record(record)
    assert result.can_score and result.record.ua_version == (999999, 999999, 999999)
    assert not any(issue.code == "invalid_ua_version" for issue in result.issues)


def test_pandas_raw_ingestion_matches_csv_reader_on_empty_and_literal_na():
    source = "session_id,battery_level,granted_permissions\ns1,,\ns2,NA,camera\n"
    expected = list(csv.DictReader(StringIO(source)))
    actual = pd.read_csv(StringIO(source), dtype=str, keep_default_na=False).to_dict("records")
    assert actual == expected
    assert actual[0]["battery_level"] == "" and actual[1]["battery_level"] == "NA"


def test_ua_mismatch_is_reported_without_overwriting_category(record):
    record["client_ua"] = "GCApp/4.2.1 (os_b; build=beta)"
    result = validate_record(record)
    assert result.can_score and result.record.categorical["os_family"] == "os_a"
    assert sum(issue.code == "ua_attribute_mismatch" for issue in result.issues) == 2


@pytest.mark.parametrize("filename,expected_rows,expected_nonroutine", [
    ("sessions_train.csv", 15368, 0),
    ("stream_sessions.csv", 4430, 8),
])
def test_provided_records_are_recoverable(filename, expected_rows, expected_nonroutine):
    """Validate the assignment inputs; this does not generate model scores."""
    path = Path(__file__).resolve().parents[1] / filename
    rows = 0
    nonroutine = 0
    with path.open(encoding="utf-8", newline="") as source:
        for record in csv.DictReader(source):
            result = validate_record(record)
            assert result.can_score, (record.get("session_id"), result.issues)
            rows += 1
            nonroutine += any(issue.should_warn for issue in result.issues)
    assert rows == expected_rows
    assert nonroutine == expected_nonroutine
