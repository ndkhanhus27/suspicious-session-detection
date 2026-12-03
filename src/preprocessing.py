"""Build unfitted preprocessing for the shared extracted-feature schema."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import CATEGORICAL_COLUMNS
from .features import NUMERIC_FEATURE_COLUMNS


def build_preprocessor() -> ColumnTransformer:
    """Create a fresh preprocessor; fit only on each training fold.

    Input is the 71-column DataFrame returned by extract_batch. Numeric NaNs
    use training medians; an entirely missing training column stays present
    and uses zero because no median exists. Missing categories use a constant.
    Unknown categories produce zero indicators without changing output width.

    Output width is 68 plus the category count learned during fit, normally
    78 on the complete assignment training data. This function does not fit.
    """
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant", fill_value="__missing__", keep_empty_features=True,
        )),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, list(NUMERIC_FEATURE_COLUMNS)),
            ("categorical", categorical, list(CATEGORICAL_COLUMNS)),
        ],
        remainder="drop",
    )
