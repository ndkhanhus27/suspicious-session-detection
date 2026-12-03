"""Deterministic feature extraction from already validated sessions."""

from collections.abc import Iterable
import math

import pandas as pd

from . import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, PERMISSION_NAMES, SENSOR_NAMES
from .validation import NormalizedSession, ValidationResult

ORIGINAL_NUMERIC_COLUMNS = tuple(column for column in NUMERIC_COLUMNS if column != "hour_of_day")
SENSOR_FEATURE_COLUMNS = (
    ("sensor_count",)
    + tuple(f"sensor_{sensor}_present" for sensor in SENSOR_NAMES)
    + tuple(f"sensor_{sensor}_{stat}" for sensor in SENSOR_NAMES for stat in ("mean", "var", "n"))
    + ("sensor_var_mean",)
)
PERMISSION_FEATURE_COLUMNS = ("permission_count",) + tuple(
    f"permission_has_{permission.replace('.', '_')}" for permission in PERMISSION_NAMES
)
UA_FEATURE_COLUMNS = ("ua_major", "ua_minor", "ua_patch")
TIME_FEATURE_COLUMNS = ("utc_hour_sin", "utc_hour_cos", "weekday_sin", "weekday_cos")
HOUR_FEATURE_COLUMNS = ("hour_of_day_sin", "hour_of_day_cos")
NUMERIC_FEATURE_COLUMNS = (
    SENSOR_FEATURE_COLUMNS + PERMISSION_FEATURE_COLUMNS + UA_FEATURE_COLUMNS
    + TIME_FEATURE_COLUMNS + HOUR_FEATURE_COLUMNS + ORIGINAL_NUMERIC_COLUMNS
)
FEATURE_COLUMNS = NUMERIC_FEATURE_COLUMNS + CATEGORICAL_COLUMNS


def extract_sensor_features(record: NormalizedSession) -> dict[str, float]:
    sensors = record.sensors
    if sensors is None:
        return dict.fromkeys(SENSOR_FEATURE_COLUMNS, math.nan)

    features = {"sensor_count": float(len(sensors))}
    for sensor in SENSOR_NAMES:
        features[f"sensor_{sensor}_present"] = float(sensor in sensors)
        for stat in ("mean", "var", "n"):
            features[f"sensor_{sensor}_{stat}"] = sensors.get(sensor, {}).get(stat, math.nan)
    variances = [stats["var"] for stats in sensors.values() if math.isfinite(stats["var"])]
    # Ignore absent/invalid readings. No valid readings means unknown, not zero.
    features["sensor_var_mean"] = math.fsum(value / len(variances) for value in variances) if variances else math.nan
    return features


def extract_permission_features(record: NormalizedSession) -> dict[str, float]:
    if record.permissions is None:
        return dict.fromkeys(PERMISSION_FEATURE_COLUMNS, math.nan)
    permissions = set(record.permissions)
    return {
        "permission_count": float(len(permissions)),
        **{
            f"permission_has_{permission.replace('.', '_')}": float(permission in permissions)
            for permission in PERMISSION_NAMES
        },
    }


def extract_ua_features(record: NormalizedSession) -> dict[str, float]:
    version = record.ua_version if record.ua_version is not None else (math.nan,) * 3
    return dict(zip(UA_FEATURE_COLUMNS, map(float, version)))


def _cyclical(value: float, period: int) -> tuple[float, float]:
    if not math.isfinite(value):
        return math.nan, math.nan
    angle = 2 * math.pi * value / period
    return math.sin(angle), math.cos(angle)


def extract_timestamp_features(record: NormalizedSession) -> dict[str, float]:
    if record.timestamp is None:
        return dict.fromkeys(TIME_FEATURE_COLUMNS, math.nan)
    hour = _cyclical(record.timestamp.hour, 24)
    weekday = _cyclical(record.timestamp.weekday(), 7)
    return dict(zip(TIME_FEATURE_COLUMNS, hour + weekday))


def extract_numeric_features(record: NormalizedSession) -> dict[str, float]:
    features = dict(zip(HOUR_FEATURE_COLUMNS, _cyclical(record.numeric["hour_of_day"], 24)))
    features.update({column: record.numeric[column] for column in ORIGINAL_NUMERIC_COLUMNS})
    return features


def extract_categorical_features(record: NormalizedSession) -> dict[str, str | float]:
    # Normalize categorical missing values to NaN for the later sklearn imputer.
    return {
        column: record.categorical[column] if record.categorical[column] is not None else math.nan
        for column in CATEGORICAL_COLUMNS
    }


def extract_features(result: ValidationResult) -> dict[str, str | float]:
    """Return 68 numeric and three categorical fields in fixed order.

    Rejected records raise ValueError; callers must log/reject them explicitly.
    This function never parses raw input, imputes, or learns dataset statistics.
    """
    if not isinstance(result, ValidationResult):
        raise TypeError("extract_features requires a ValidationResult")
    if not result.can_score:
        raise ValueError("Cannot extract features from a rejected record")
    record = result.record
    features = {}
    for extractor in (
        extract_sensor_features, extract_permission_features, extract_ua_features,
        extract_timestamp_features, extract_numeric_features, extract_categorical_features,
    ):
        features.update(extractor(record))
    return {column: features[column] for column in FEATURE_COLUMNS}


def extract_batch(results: Iterable[ValidationResult]) -> pd.DataFrame:
    """Apply identical extraction per result, preserving input order and row count.

    Rejecting any input raises ValueError instead of silently dropping a row.
    Callers retain session IDs and issues separately from this feature matrix.
    """
    frame = pd.DataFrame.from_records(
        [extract_features(result) for result in results], columns=FEATURE_COLUMNS,
    )
    frame = frame.astype({column: float for column in NUMERIC_FEATURE_COLUMNS})
    return frame.astype({column: object for column in CATEGORICAL_COLUMNS})
