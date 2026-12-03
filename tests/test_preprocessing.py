"""Check fit boundaries, missing values, and inference compatibility."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from sklearn.exceptions import NotFittedError

from src import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS
from src.features import FEATURE_COLUMNS, NUMERIC_FEATURE_COLUMNS, extract_batch
from src.preprocessing import build_preprocessor
from src.validation import validate_record


@pytest.fixture
def training_features():
    frame = pd.DataFrame(1.0, index=range(3), columns=NUMERIC_FEATURE_COLUMNS)
    frame["handshake_ms"] = [10.0, 20.0, np.nan]
    frame["connection_type"] = ["wifi", "cellular", "wifi"]
    frame["os_family"] = ["os_a", "os_b", "os_a"]
    frame["app_build_channel"] = ["stable", "beta", "stable"]
    return frame.loc[:, FEATURE_COLUMNS]


def test_builder_does_not_fit_and_each_instance_is_independent(training_features):
    first = build_preprocessor()
    second = build_preprocessor()
    with pytest.raises(NotFittedError):
        first.transform(training_features)
    first.fit(training_features)
    with pytest.raises(NotFittedError):
        second.transform(training_features)


def test_numeric_median_then_scaling_uses_training_only(training_features):
    preprocessor = build_preprocessor().fit(training_features)
    numeric = preprocessor.named_transformers_["numeric"]
    index = NUMERIC_FEATURE_COLUMNS.index("handshake_ms")
    assert numeric["imputer"].statistics_[index] == 15
    assert numeric["scaler"].mean_[index] == 15
    assert numeric["scaler"].var_[index] == pytest.approx(50 / 3)
    before_medians = numeric["imputer"].statistics_.copy()
    before_means = numeric["scaler"].mean_.copy()
    before_categories = [values.copy() for values in preprocessor.named_transformers_["categorical"]["encoder"].categories_]

    inference = training_features.iloc[:2].copy()
    inference["handshake_ms"] = [np.nan, 10000]
    inference["connection_type"] = "satellite"
    output = preprocessor.transform(inference)
    assert output[0, index] == pytest.approx(0)
    assert output[1, index] > 1000
    assert_array_equal(numeric["imputer"].statistics_, before_medians)
    assert_array_equal(numeric["scaler"].mean_, before_means)
    for before, after in zip(before_categories, preprocessor.named_transformers_["categorical"]["encoder"].categories_):
        assert_array_equal(before, after)


def test_entirely_missing_numeric_column_stays_in_schema(training_features):
    training_features["sensor_gyro_var"] = np.nan
    preprocessor = build_preprocessor().fit(training_features)
    output = preprocessor.transform(training_features)
    index = NUMERIC_FEATURE_COLUMNS.index("sensor_gyro_var")
    assert output.shape[1] == len(NUMERIC_FEATURE_COLUMNS) + 6
    assert_array_equal(output[:, index], 0)
    inference = training_features.iloc[:1].copy()
    inference["sensor_gyro_var"] = 0.82
    assert preprocessor.transform(inference)[0, index] == pytest.approx(0.82)


def test_missing_categories_are_imputed_including_all_missing_column(training_features):
    training_features["connection_type"] = np.nan
    training_features["os_family"] = ["os_a", np.nan, "os_b"]
    preprocessor = build_preprocessor().fit(training_features)
    names = list(preprocessor.get_feature_names_out())
    output = preprocessor.transform(training_features)
    missing_connection = names.index("categorical__connection_type___missing__")
    missing_os = names.index("categorical__os_family___missing__")
    assert_array_equal(output[:, missing_connection], 1)
    assert_array_equal(output[:, missing_os], [0, 1, 0])
    assert np.isfinite(output).all()


def test_unknown_categories_transform_to_zero_indicators(training_features):
    preprocessor = build_preprocessor().fit(training_features)
    inference = training_features.iloc[:1].copy()
    for column in CATEGORICAL_COLUMNS:
        inference[column] = "never_seen_in_training"
    output = preprocessor.transform(inference)
    assert output.shape == (1, len(NUMERIC_FEATURE_COLUMNS) + 6)
    assert_array_equal(output[:, len(NUMERIC_FEATURE_COLUMNS):], 0)
    assert np.isfinite(output).all()


def test_extra_columns_do_not_leak_and_column_order_is_name_based(training_features):
    preprocessor = build_preprocessor().fit(training_features)
    expected = preprocessor.transform(training_features)
    reordered = training_features.loc[:, list(reversed(FEATURE_COLUMNS))].copy()
    reordered["label"] = 1
    reordered["session_id"] = "ignored"
    assert_allclose(preprocessor.transform(reordered), expected)
    assert not any("label" in name or "session_id" in name for name in preprocessor.get_feature_names_out())


def test_batch_and_single_transform_match(training_features):
    preprocessor = build_preprocessor().fit(training_features)
    batch = preprocessor.transform(training_features)
    single = np.vstack([
        preprocessor.transform(training_features.iloc[[index]])
        for index in range(len(training_features))
    ])
    assert_allclose(batch, single)


@pytest.mark.parametrize("column", CATEGORICAL_COLUMNS)
@pytest.mark.parametrize("missing", [None, np.nan, ""])
def test_raw_missing_category_flows_through_validation_extraction_and_imputation(column, missing):
    raw = {
        **dict.fromkeys(NUMERIC_COLUMNS, 1),
        "session_id": "complete", "sensor_payload": "{}",
        "granted_permissions": "camera", "event_ts": "2026-09-01T01:00:00Z",
        "client_ua": "GCApp/4.2.1 (os_a; build=stable)",
        "connection_type": "wifi", "os_family": "os_a", "app_build_channel": "stable",
    }
    incomplete = {**raw, "session_id": "missing_category", column: missing}
    result = validate_record(incomplete)
    assert result.can_score and result.record.categorical[column] is None
    frame = extract_batch([validate_record(raw), result])
    assert pd.isna(frame.loc[1, column]) and frame.loc[1, column] is not None
    preprocessor = build_preprocessor().fit(frame)
    categorical = preprocessor.named_transformers_["categorical"]
    imputed = categorical["imputer"].transform(frame.loc[:, list(CATEGORICAL_COLUMNS)])
    assert imputed[1, CATEGORICAL_COLUMNS.index(column)] == "__missing__"
    output = preprocessor.transform(frame)
    feature_name = f"categorical__{column}___missing__"
    index = list(preprocessor.get_feature_names_out()).index(feature_name)
    assert_array_equal(output[:, index], [0, 1])
    assert np.isfinite(output).all()


def test_fitted_preprocessor_survives_joblib_roundtrip(training_features, tmp_path):
    preprocessor = build_preprocessor().fit(training_features)
    artifact = tmp_path / "preprocessor.joblib"
    joblib.dump(preprocessor, artifact)
    loaded = joblib.load(artifact)
    assert_allclose(loaded.transform(training_features), preprocessor.transform(training_features))
    assert_array_equal(loaded.get_feature_names_out(), preprocessor.get_feature_names_out())


def test_real_train_subset_handles_entire_stream_without_fitting_on_it():
    root = Path(__file__).resolve().parents[1]
    train = pd.read_csv(root / "sessions_train.csv", nrows=512, dtype=str, keep_default_na=False)
    stream = pd.read_csv(root / "stream_sessions.csv", dtype=str, keep_default_na=False)
    train_features = extract_batch(validate_record(row) for row in train.to_dict("records"))
    stream_features = extract_batch(validate_record(row) for row in stream.to_dict("records"))
    preprocessor = build_preprocessor().fit(train_features)
    output = preprocessor.transform(stream_features)
    encoder = preprocessor.named_transformers_["categorical"]["encoder"]
    expected_width = len(NUMERIC_FEATURE_COLUMNS) + sum(len(categories) for categories in encoder.categories_)
    assert output.shape == (4430, expected_width)
    assert np.isfinite(output).all()
    nonroutine = [
        "h_003290", "h_000748", "h_001175", "h_004034",
        "h_000386", "h_003196", "h_002317", "h_001300",
    ]
    positions = stream.index[stream["session_id"].isin(nonroutine)]
    assert len(positions) == 8
    assert_allclose(output[positions], np.vstack([
        preprocessor.transform(stream_features.iloc[[index]]) for index in positions
    ]))
