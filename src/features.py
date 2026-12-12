"""
Feature engineering and leak-free scikit-learn preprocessing pipelines.

All imputers, encoders, and scalers are encapsulated inside scikit-learn
ColumnTransformer / Pipeline objects so they are fitted exclusively on
training folds (preventing train/test data leakage).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Exact model input columns (never include price-derived features)
NUMERIC_INPUT_COLS = ["area_sqyd", "bedrooms", "bathrooms"]
CATEGORICAL_INPUT_COLS = ["locality"]
FEATURE_COLUMNS = CATEGORICAL_INPUT_COLS + NUMERIC_INPUT_COLS


class RoomAndAreaFeatures(BaseEstimator, TransformerMixin):
    """
    Create domain-relevant property features from imputed numeric inputs.

    Input columns expected in order: ['area_sqyd', 'bedrooms', 'bathrooms'].
    Outputs 7 features:
      - area_sqyd: plot/floor size in square yards
      - bedrooms: bedroom count
      - bathrooms: bathroom count
      - log_area: log1p(area_sqyd) to capture diminishing marginal price per sq yd
      - total_rooms: bedrooms + bathrooms
      - bath_per_bed: bathrooms / max(bedrooms, 1)
      - area_per_room: area_sqyd / max(bedrooms + bathrooms, 1)
    """

    OUTPUT_NAMES = [
        "area_sqyd",
        "bedrooms",
        "bathrooms",
        "log_area",
        "total_rooms",
        "bath_per_bed",
        "area_per_room",
    ]

    def fit(self, X: np.ndarray, y: object = None) -> "RoomAndAreaFeatures":
        """Stateless transformer; records feature count for sklearn compatibility."""
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Compute engineered numeric features without touching the target."""
        arr = np.asarray(X, dtype=float)
        area = np.clip(arr[:, 0], 1.0, None)
        beds = np.clip(arr[:, 1], 1.0, None)
        baths = np.clip(arr[:, 2], 1.0, None)

        log_area = np.log1p(area)
        total_rooms = beds + baths
        bath_per_bed = baths / beds
        area_per_room = area / total_rooms

        return np.column_stack([
            area,
            beds,
            baths,
            log_area,
            total_rooms,
            bath_per_bed,
            area_per_room,
        ])

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """Return clean feature names for downstream importance & SHAP plots."""
        return np.array(self.OUTPUT_NAMES, dtype=object)


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """
    Build a ColumnTransformer for Karachi property inputs.

    Parameters
    ----------
    scale_numeric : bool
        Set True for linear models (LinearRegression, Ridge) and False for
        tree-based models (DecisionTree, RandomForest, GradientBoosting, XGBoost).
    """
    num_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
        ("engineer", RoomAndAreaFeatures()),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=num_steps)

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_INPUT_COLS),
            ("cat", categorical_pipeline, CATEGORICAL_INPUT_COLS),
        ],
        verbose_feature_names_out=False,
    )


def extract_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Select non-leaky input columns X and target series y (price_pkr)."""
    X = df[FEATURE_COLUMNS].copy()
    y = df["price_pkr"].astype(float).copy()
    return X, y
