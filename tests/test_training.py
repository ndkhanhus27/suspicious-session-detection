"""Check grouped evaluation, row alignment, and the exported artifact."""

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from src import NUMERIC_COLUMNS
from src.features import FEATURE_COLUMNS
from src import train


@pytest.fixture
def raw_training():
    rows = []
    for account in range(12):
        for session in range(6):
            label = int(session >= 4)
            rows.append({
                **{column: "1" for column in NUMERIC_COLUMNS},
                "session_id": f"s_{account}_{session}", "account_id": f"account_{account}",
                "label": str(label), "event_ts": "2026-09-01T05:00:00Z",
                "sensor_payload": '{"gyro":{"mean":0,"var":0.8,"n":5}}',
                "granted_permissions": "camera;loc.fine",
                "client_ua": "GCApp/4.2.1 (os_a; build=stable)",
                "connection_type": "wifi", "os_family": "os_a", "app_build_channel": "stable",
                "handshake_ms": str(120 + account if label else 12 + account * 0.2),
            })
    return pd.DataFrame(rows)


def test_preparation_preserves_positional_mapping(raw_training):
    shuffled = raw_training.sample(frac=1, random_state=7)
    original = shuffled.copy(deep=True)
    data = train.prepare_training_data(shuffled)
    assert data.session_ids.tolist() == shuffled["session_id"].tolist()
    assert data.groups.tolist() == shuffled["account_id"].tolist()
    assert data.y.tolist() == shuffled["label"].astype(int).tolist()
    assert_allclose(data.X["handshake_ms"], shuffled["handshake_ms"].astype(float))
    assert tuple(data.X.columns) == FEATURE_COLUMNS
    pd.testing.assert_frame_equal(shuffled, original)


@pytest.mark.parametrize("column,value,message", [
    ("session_id", "", "Rejected training record"),
    ("account_id", "  ", "account IDs"),
    ("account_id", None, "account IDs"),
    ("label", "2", "labels"),
    ("label", None, "labels"),
])
def test_bad_training_metadata_fails_fast(raw_training, column, value, message):
    raw_training.loc[4, column] = value
    with pytest.raises(ValueError, match=message):
        train.prepare_training_data(raw_training)


def test_missing_column_and_duplicate_session_ids_are_rejected(raw_training):
    with pytest.raises(ValueError, match="Missing training columns"):
        train.prepare_training_data(raw_training.drop(columns="retry_count"))
    raw_training.loc[1, "session_id"] = " " + raw_training.loc[0, "session_id"] + " "
    with pytest.raises(ValueError, match="unique"):
        train.prepare_training_data(raw_training)


def test_account_whitespace_is_normalized_before_grouping(raw_training):
    raw_training.loc[0, "account_id"] = " account_0 "
    data = train.prepare_training_data(raw_training)
    assert data.groups.nunique() == 12 and data.groups.iloc[0] == "account_0"


def test_metrics_use_fixed_threshold_and_confusion_matrix():
    result = train.calculate_metrics([0, 1, 0, 1], [0.1, 0.8, 0.6, 0.4])
    assert result["precision"] == result["recall"] == result["f1"] == 0.5
    assert result["confusion_matrix"] == [[1, 1], [1, 1]]
    assert result["average_precision"] == pytest.approx(5 / 6)
    with pytest.raises(ValueError, match="Threshold"):
        train.calculate_metrics([0, 1], [0.1, 0.8], 2)
    with pytest.raises(ValueError, match="finite"):
        train.calculate_metrics([0, 1], [np.nan, 0.8])


@pytest.mark.parametrize("scores", [
    [[0.9, 0.1], [0.2, 0.8]], [[0.1], [0.8]], np.array(0.5),
])
def test_metrics_reject_non_vector_risk_scores(scores):
    with pytest.raises(ValueError, match="one-dimensional"):
        train.calculate_metrics([0, 1], scores)


def test_folds_are_fresh_account_disjoint_and_preprocessing_fits_only_train(raw_training, monkeypatch):
    data = train.prepare_training_data(raw_training)
    models = []
    original_builder = train.build_model

    def capture(random_state):
        model = original_builder(random_state)
        models.append(model)
        return model

    monkeypatch.setattr(train, "build_model", capture)
    report, oof = train.evaluate_model(data, n_splits=3)
    splits = train.build_splitter(3).split(data.X, data.y, data.groups)
    assert len(models) == len({id(model) for model in models}) == 3
    for fold, ((fit_indices, valid_indices), model) in enumerate(zip(splits, models), start=1):
        assert not set(data.groups.iloc[fit_indices]) & set(data.groups.iloc[valid_indices])
        assert set(oof.loc[oof["fold"].eq(fold), "session_id"]) == set(data.session_ids.iloc[valid_indices])
        expected_medians = data.X.iloc[fit_indices].select_dtypes(include="number").median().fillna(0)
        imputer = model["preprocessor"].named_transformers_["numeric"]["imputer"]
        assert_allclose(imputer.statistics_, expected_medians.to_numpy())
        assert model["classifier"].class_weight is None
    assert_array_equal(oof["session_id"], data.session_ids)
    assert_array_equal(oof["label"], data.y)
    assert_array_equal(oof["account_id"], data.groups)
    assert oof.groupby("account_id")["fold"].nunique().eq(1).all()
    assert len(oof) == len(data.X) and oof["risk_score"].between(0, 1).all()
    assert report["oof_metrics"] == train.calculate_metrics(data.y, oof["risk_score"])
    for name in train.METRIC_NAMES:
        values = [fold[name] for fold in report["folds"]]
        assert report["fold_summary"][name]["mean"] == pytest.approx(np.mean(values))
        assert report["fold_summary"][name]["std"] == pytest.approx(np.std(values, ddof=1))


def test_splitter_avoids_shuffle_mapping_bug_on_assignment_data():
    from pathlib import Path

    raw = pd.read_csv(
        Path(__file__).resolve().parents[1] / "sessions_train.csv",
        dtype=str, keep_default_na=False,
    )
    y = raw["label"].astype(int)
    groups = raw["account_id"]
    splitter = train.build_splitter(5)
    assert splitter.shuffle is False and splitter.random_state is None
    splits = list(splitter.split(raw, y, groups))
    coverage = np.zeros(len(raw), dtype=int)
    rates = []
    for fit_indices, valid_indices in splits:
        assert not set(groups.iloc[fit_indices]) & set(groups.iloc[valid_indices])
        assert y.iloc[valid_indices].nunique() == 2
        coverage[valid_indices] += 1
        rates.append(y.iloc[valid_indices].mean())
    assert_array_equal(coverage, 1)
    # Guard against the observed 0.4%-10.3% spread, using labels only.
    # Account isolation prevents demanding identical per-fold class ratios.
    assert max(rates) - min(rates) < 0.03


def test_insufficient_groups_and_single_class_folds_fail(raw_training):
    data = train.prepare_training_data(raw_training)
    with pytest.raises(ValueError, match="account per fold"):
        train.evaluate_model(data, n_splits=20)
    raw_training["account_id"] = raw_training["label"].map({"0": "normal_only", "1": "suspicious_only"})
    pure_groups = train.prepare_training_data(raw_training)
    with pytest.raises(ValueError, match="both label classes"):
        train.evaluate_model(pure_groups, n_splits=2)


def test_exported_model_is_final_refit_and_matches_metadata(raw_training, tmp_path):
    source = tmp_path / "training.csv"
    raw_training.to_csv(source, index=False)
    artifacts = tmp_path / "artifacts"
    outputs = tmp_path / "outputs"
    report = train.run_training(source, artifacts, outputs, n_splits=3)
    saved_metrics = json.loads((outputs / "metrics.json").read_text())
    assert saved_metrics == report
    metadata = json.loads((artifacts / "model_metadata.json").read_text())
    model = joblib.load(artifacts / "model.joblib")
    data = train.prepare_training_data(raw_training)
    scores = model.predict_proba(data.X)[:, 1]
    assert np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()
    assert metadata["feature_columns"] == list(FEATURE_COLUMNS)
    assert metadata["training_rows"] == len(data.X)
    assert metadata["input_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert metadata["model_sha256"] == hashlib.sha256((artifacts / "model.joblib").read_bytes()).hexdigest()
    assert metadata["transformed_feature_count"] == len(model["preprocessor"].get_feature_names_out())
    imputer = model["preprocessor"].named_transformers_["numeric"]["imputer"]
    assert_allclose(imputer.statistics_, data.X.select_dtypes(include="number").median().fillna(0))
    oof = pd.read_csv(outputs / "oof_predictions.csv")
    assert oof["session_id"].tolist() == data.session_ids.tolist()
    assert oof["fold"].between(1, 3).all()
    assert len(oof) == len(data.X)
