"""Normalize raw records and return structured issues without logging or fitting."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from numbers import Real
import re
from typing import Any, Literal

import pandas as pd

from . import (
    CATEGORICAL_COLUMNS, COUNT_COLUMNS, EXPECTED_MISSING_COLUMNS,
    NONNEGATIVE_COLUMNS, NUMERIC_COLUMNS, PERMISSION_NAMES, RATIO_COLUMNS,
    SENSOR_NAMES,
)

IssueCategory = Literal[
    "expected_missing", "unexpected_missing", "malformed", "compatibility_warning",
]


@dataclass(frozen=True)
class ValidationIssue:
    column: str
    code: str
    category: IssueCategory
    message: str

    @property
    def should_warn(self) -> bool:
        """Callers log nonroutine issues; expected missing values use counters."""
        return self.category != "expected_missing"


@dataclass
class NormalizedSession:
    session_id: str
    sensors: dict[str, dict[str, float]] | None
    permissions: tuple[str, ...] | None
    timestamp: datetime | None
    numeric: dict[str, float]
    categorical: dict[str, str | None]
    ua_version: tuple[int, int, int] | None
    ua_os: str | None
    ua_build: str | None


@dataclass
class ValidationResult:
    record: NormalizedSession | None
    issues: tuple[ValidationIssue, ...]

    @property
    def can_score(self) -> bool:
        return self.record is not None


def _missing(value: Any) -> bool:
    if isinstance(value, str):
        return not value.strip()
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _issue(column: str, code: str, category: IssueCategory, message: str):
    return ValidationIssue(column, code, category, message)


def parse_numeric(value: Any, column: str) -> tuple[float, tuple[ValidationIssue, ...]]:
    """Return a valid number or NaN; recognize the source's explicit N/A token."""
    if _missing(value) or (isinstance(value, str) and value.strip().lower() == "n/a"):
        category = "expected_missing" if column in EXPECTED_MISSING_COLUMNS else "unexpected_missing"
        return math.nan, (_issue(column, "missing_numeric", category, "Numeric value is missing"),)
    try:
        if isinstance(value, bool) or not isinstance(value, (str, Real)):
            raise ValueError("Not a numeric scalar")
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return math.nan, (_issue(column, "invalid_numeric", "malformed", "Cannot convert value to numeric"),)

    error = None
    if not math.isfinite(number):
        error = "Numeric value is not finite"
    elif column in NONNEGATIVE_COLUMNS and number < 0:
        error = "Numeric value must be nonnegative"
    elif column in RATIO_COLUMNS and not 0 <= number <= 1:
        error = "Ratio must be between zero and one"
    elif column == "hour_of_day" and not 0 <= number <= 23:
        error = "Hour must be between zero and 23"
    elif column in COUNT_COLUMNS | {"hour_of_day"} and not number.is_integer():
        error = "Count or hour must be an integer"
    if error:
        return math.nan, (_issue(column, "invalid_numeric", "malformed", error),)
    return number, ()


def parse_timestamp(value: Any) -> tuple[datetime | None, tuple[ValidationIssue, ...]]:
    """Require a timezone-aware timestamp and normalize it to UTC."""
    if _missing(value):
        return None, (_issue("event_ts", "missing_timestamp", "malformed", "Timestamp is missing"),)
    try:
        timestamp = value if isinstance(value, datetime) else datetime.fromisoformat(value.strip())
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("Timezone is required")
        return timestamp.astimezone(timezone.utc), ()
    except (TypeError, ValueError, AttributeError, OverflowError):
        return None, (_issue("event_ts", "invalid_timestamp", "malformed", "Expected an ISO 8601 timestamp with timezone"),)


def _reject_json_constant(value: str):
    raise ValueError(f"Nonstandard JSON constant: {value}")


def parse_sensor_payload(value: Any) -> tuple[dict[str, dict[str, float]] | None, tuple[ValidationIssue, ...]]:
    """None means unreadable payload; an absent key in a valid dict means absent sensor."""
    try:
        payload = json.loads(value, parse_constant=_reject_json_constant)
    except (TypeError, ValueError, RecursionError):
        return None, (_issue("sensor_payload", "invalid_json", "malformed", "Sensor payload is not valid JSON"),)
    if not isinstance(payload, dict):
        return None, (_issue("sensor_payload", "invalid_sensor_structure", "malformed", "Sensor payload must be an object"),)

    sensors = {}
    issues = []
    for sensor, stats in payload.items():
        if sensor not in SENSOR_NAMES:
            issues.append(_issue("sensor_payload", "unknown_sensor", "compatibility_warning", f"Ignore unknown sensor: {sensor}"))
            continue
        sensors[sensor] = {field: math.nan for field in ("mean", "var", "n")}
        if not isinstance(stats, dict):
            issues.append(_issue("sensor_payload", "invalid_sensor_structure", "malformed", f"{sensor}: statistics must be an object"))
            continue
        for field in ("mean", "var", "n"):
            number = stats.get(field)
            valid = isinstance(number, Real) and not isinstance(number, bool)
            if valid:
                try:
                    valid = math.isfinite(number)
                except OverflowError:
                    valid = False
            if valid and field == "var":
                valid = number >= 0
            if valid and field == "n":
                valid = number >= 0 and number == int(number)
            if valid:
                sensors[sensor][field] = float(number)
            else:
                issues.append(_issue("sensor_payload", "invalid_sensor_statistic", "malformed", f"{sensor}: missing or invalid {field}"))
        if set(stats) - {"mean", "var", "n"}:
            issues.append(_issue("sensor_payload", "extra_sensor_keys", "compatibility_warning", f"{sensor}: ignore extra statistic keys"))
    return sensors, tuple(issues)


def _parse_permissions(value: Any):
    # An explicit empty string means no permissions; null means unknown.
    if not isinstance(value, str):
        category = "unexpected_missing" if _missing(value) else "malformed"
        return None, (_issue("granted_permissions", "invalid_permissions", category, "Permission list is missing or is not text"),)
    if not value.strip():
        return (), ()
    parts = value.split(";")
    tokens = [part.strip().lower() for part in parts if part.strip()]
    issues = []
    if len(tokens) != len(set(tokens)):
        issues.append(_issue("granted_permissions", "duplicate_permissions", "compatibility_warning", "Deduplicate permission tokens"))
    if any(not part.strip() for part in parts):
        issues.append(_issue("granted_permissions", "empty_permission_token", "compatibility_warning", "Ignore empty permission tokens"))
    for token in set(tokens):
        if not re.fullmatch(r"[a-z][a-z0-9_.]*", token):
            issues.append(_issue("granted_permissions", "invalid_permission", "malformed", "Ignore malformed permission token"))
        elif token not in PERMISSION_NAMES:
            issues.append(_issue("granted_permissions", "unknown_permission", "compatibility_warning", "Ignore permission outside fixed schema"))
    return tuple(name for name in PERMISSION_NAMES if name in tokens), tuple(issues)


_UA_FORMATS = (
    r"gcapp/\d+\.\d+\.\d+\s*\(os_[a-z0-9]+;\s*build=[a-z0-9_]+\)",
    r"gcapp-\d+\.\d+\.\d+-[a-z0-9_]+\s+os_[a-z0-9]+",
    r"os_[a-z0-9]+\s+gcapp\s+v\d+\.\d+\.\d+\s+\[[a-z0-9_]+\]",
)
MAX_VERSION_COMPONENT_DIGITS = 6


def _parse_ua(value: Any, categorical: dict[str, str | None]):
    text = " ".join(value.strip().lower().split()) if isinstance(value, str) else ""
    version_match = re.search(r"\bgcapp(?:/|-|\s+v)(\d+)\.(\d+)\.(\d+)\b", text)
    os_match = re.search(r"\b(os_[a-z0-9]+)\b", text)
    build_match = re.search(r"(?:build=([a-z0-9_]+)|\[([a-z0-9_]+)\]|gcapp-\d+\.\d+\.\d+-([a-z0-9_]+))", text)
    issues = []
    version = None
    if version_match:
        parts = version_match.groups()
        # Check before int conversion: Python rejects extremely long integers,
        # and unbounded values may overflow later when features become floats.
        if any(len(part) > MAX_VERSION_COMPONENT_DIGITS for part in parts):
            issues.append(_issue(
                "client_ua", "invalid_ua_version", "malformed",
                f"Version components must contain at most {MAX_VERSION_COMPONENT_DIGITS} digits",
            ))
        else:
            version = tuple(int(part) for part in parts)
    os_name = os_match.group(1) if os_match else None
    build = next((part for part in build_match.groups() if part), None) if build_match else None
    if not any(re.fullmatch(pattern, text) for pattern in _UA_FORMATS):
        issues.append(_issue("client_ua", "unrecognized_ua", "compatibility_warning", "Unrecognized UA format; retain successfully parsed attributes"))
    for parsed, expected, field in (
        (os_name, categorical["os_family"], "OS"),
        (build, categorical["app_build_channel"], "build"),
    ):
        if parsed is not None and expected is not None and parsed != expected:
            issues.append(_issue("client_ua", "ua_attribute_mismatch", "compatibility_warning", f"Parsed {field} differs from dedicated column"))
    return version, os_name, build, tuple(issues)


def validate_record(raw_record: Mapping[str, Any]) -> ValidationResult:
    """Parse once without mutating input. Only an unusable identifier rejects a mapping."""
    if not isinstance(raw_record, Mapping):
        return ValidationResult(None, (_issue("record", "invalid_record", "malformed", "Record must be a mapping"),))
    session_id = raw_record.get("session_id")
    if not isinstance(session_id, str) or not session_id.strip():
        return ValidationResult(None, (_issue("session_id", "missing_session_id", "malformed", "A nonempty text session ID is required"),))

    issues = []
    sensors, sensor_issues = parse_sensor_payload(raw_record.get("sensor_payload"))
    issues.extend(sensor_issues)
    timestamp, timestamp_issues = parse_timestamp(raw_record.get("event_ts"))
    issues.extend(timestamp_issues)
    permissions, permission_issues = _parse_permissions(raw_record.get("granted_permissions"))
    issues.extend(permission_issues)
    numeric = {}
    for column in NUMERIC_COLUMNS:
        numeric[column], numeric_issues = parse_numeric(raw_record.get(column), column)
        issues.extend(numeric_issues)

    categorical = {}
    for column in CATEGORICAL_COLUMNS:
        value = raw_record.get(column)
        if _missing(value):
            categorical[column] = None
            issues.append(_issue(column, "missing_category", "unexpected_missing", "Category is missing"))
        elif isinstance(value, str):
            # Vocabulary belongs to the fitted encoder, not this validator.
            categorical[column] = value.strip().lower()
        else:
            categorical[column] = None
            issues.append(_issue(column, "invalid_category", "malformed", "Category must be text"))
    version, ua_os, ua_build, ua_issues = _parse_ua(raw_record.get("client_ua"), categorical)
    issues.extend(ua_issues)
    record = NormalizedSession(
        session_id=session_id.strip(), sensors=sensors, permissions=permissions,
        timestamp=timestamp, numeric=numeric, categorical=categorical,
        ua_version=version, ua_os=ua_os, ua_build=ua_build,
    )
    return ValidationResult(record, tuple(issues))
