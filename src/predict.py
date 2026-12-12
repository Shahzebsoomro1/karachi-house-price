"""
Inference helper for Karachi House Price Estimator.

Loads the saved regression model, prediction-interval quantile bundle,
training-set locality statistics, and model metadata to produce:
  1. Point price estimate in PKR (and formatted Crore/Lakh string),
  2. Calibrated 80% likely price range (low to high),
  3. Locality median price, median PKR/sq yd, and listing count,
  4. Out-of-range input validation warnings (never crashing on edge inputs).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    CRORE,
    INTERVAL_MODELS_PATH,
    LAKH,
    LOCALITY_STATS_PATH,
    MODEL_META_PATH,
    PRICE_MODEL_PATH,
    SQFT_PER_SQYD,
    SQYD_PER_KANAL,
    SQYD_PER_MARLA,
)

AREA_UNIT_TO_SQYD = {
    "Sq. Yd. (Square Yards)": 1.0,
    "Sq. Ft. (Square Feet)": 1.0 / SQFT_PER_SQYD,
    "Marla": SQYD_PER_MARLA,
    "Kanal": SQYD_PER_KANAL,
}


def convert_to_sqyd(value: float, unit: str) -> float:
    """Convert user-entered area from Sq. Yd., Sq. Ft., Marla, or Kanal into Sq. Yd."""
    factor = AREA_UNIT_TO_SQYD.get(unit)
    if factor is None:
        raise ValueError(f"Unsupported area unit: {unit}")
    area = float(value) * factor
    if not np.isfinite(area) or area <= 0:
        raise ValueError("Area must be a finite number greater than zero.")
    return area


def format_pkr(amount_pkr: float) -> str:
    """Format a numeric PKR amount into readable Crore / Lakh notation."""
    if amount_pkr >= CRORE:
        return f"PKR {amount_pkr / CRORE:.2f} Crore"
    if amount_pkr >= LAKH:
        return f"PKR {amount_pkr / LAKH:.2f} Lakh"
    return f"PKR {amount_pkr:,.0f}"


def load_artifacts(directory: Path | None = None) -> tuple[Any, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load saved price model, interval models, locality stats, and metadata."""
    price_model = joblib.load(directory / "price_model.joblib" if directory else PRICE_MODEL_PATH)
    interval_bundle = joblib.load(directory / "interval_models.joblib" if directory else INTERVAL_MODELS_PATH)
    with open(directory / "locality_stats.json" if directory else LOCALITY_STATS_PATH, "r", encoding="utf-8") as f:
        locality_stats = json.load(f)
    with open(directory / "model_meta.json" if directory else MODEL_META_PATH, "r", encoding="utf-8") as f:
        model_meta = json.load(f)
    return price_model, interval_bundle, locality_stats, model_meta


def predict_property(
    locality: str,
    area_value: float,
    area_unit: str,
    bedrooms: int,
    bathrooms: int,
    artifacts: tuple[Any, dict[str, Any], dict[str, Any], dict[str, Any]] | None = None,
    property_type: str | None = None,
) -> dict[str, Any]:
    """
    Predict property price, 80% likely range, locality benchmark, and input warnings.
    """
    if artifacts is None:
        artifacts = load_artifacts()
    price_model, interval_bundle, locality_stats, model_meta = artifacts

    if "property_type" in model_meta.get("feature_columns", []):
        if property_type not in model_meta["property_type_stats"]:
            raise ValueError("Choose House or Apartment.")
        locality_stats = model_meta["property_type_stats"][property_type]
        if not isinstance(locality, str) or locality.strip() not in locality_stats or locality.startswith("_"):
            raise ValueError("This locality is not covered for the selected property type.")

    area_sqyd = convert_to_sqyd(area_value, area_unit)
    for label, count in (("Bedrooms", bedrooms), ("Bathrooms", bathrooms)):
        numeric = float(count)
        if not np.isfinite(numeric) or numeric < 1 or not numeric.is_integer():
            raise ValueError(f"{label} must be a positive whole number.")
    safe_beds = int(bedrooms)
    safe_baths = int(bathrooms)
    if not isinstance(locality, str) or not locality.strip() or locality.startswith("_"):
        raise ValueError("Choose a valid locality.")
    locality = locality.strip()
    model_locality = locality if locality in locality_stats else "Other"

    input_df = pd.DataFrame([{
        "locality": model_locality,
        "area_sqyd": float(area_sqyd),
        "bedrooms": float(safe_beds),
        "bathrooms": float(safe_baths),
    }])

    if property_type is not None:
        input_df["property_type"] = property_type

    # Point estimate in PKR
    estimate_pkr = float(np.clip(price_model.predict(input_df)[0], 100_000.0, 2_000_000_000.0))

    # 80% calibrated quantile interval
    low_raw = float(np.clip(interval_bundle["lower_model"].predict(input_df)[0], 1.0, 2_000_000_000.0))
    high_raw = float(np.clip(interval_bundle["upper_model"].predict(input_df)[0], 1.0, 2_000_000_000.0))
    low_ord, high_ord = min(low_raw, high_raw), max(low_raw, high_raw)
    margin = float(interval_bundle.get("log_margin", 0.0))

    low_pkr = float(np.expm1(np.log1p(low_ord) - margin))
    high_pkr = float(np.expm1(np.log1p(high_ord) + margin))

    # Keep the interval identical to the procedure evaluated in train.py.
    if not all(np.isfinite(value) for value in (estimate_pkr, low_pkr, high_pkr)):
        raise ValueError("The model returned a non-finite estimate. Check the model artifacts.")

    # Locality lookup stats from training data
    loc_info = locality_stats.get(model_locality, locality_stats.get("_global", {}))

    # Input range validation warnings
    warnings: list[str] = []
    if not low_pkr <= estimate_pkr <= high_pkr:
        warnings.append("The point estimate is outside the independently fitted price range; interpret this estimate with caution.")
    if locality == "Other":
        warnings.append("Other combines several rare localities; its benchmark is not specific to one neighbourhood.")
    bounds = model_meta.get("input_bounds", {})
    g_min = bounds.get("area_sqyd_min", 35.0)
    g_max = bounds.get("area_sqyd_max", 1000.0)
    if area_sqyd < g_min or area_sqyd > g_max:
        warnings.append(
            f"Entered area ({area_sqyd:,.1f} sq yd) is outside the training range "
            f"[{g_min:,.0f} - {g_max:,.0f} sq yd]; tree models cannot extrapolate reliably beyond seen sizes."
        )
    elif loc_info and (area_sqyd < loc_info.get("min_area_sqyd", g_min) or area_sqyd > loc_info.get("max_area_sqyd", g_max)):
        warnings.append(
            f"Area ({area_sqyd:,.1f} sq yd) is outside the typical range observed in {locality} "
            f"[{loc_info['min_area_sqyd']:,.0f} - {loc_info['max_area_sqyd']:,.0f} sq yd]."
        )

    if bedrooms > bounds.get("bedrooms_max", 10) or bedrooms < bounds.get("bedrooms_min", 1):
        warnings.append(
            f"Bedrooms ({bedrooms}) is outside the training range "
            f"[{bounds.get('bedrooms_min', 1)} - {bounds.get('bedrooms_max', 10)}]."
        )
    if bathrooms > bounds.get("bathrooms_max", 10) or bathrooms < bounds.get("bathrooms_min", 1):
        warnings.append(
            f"Bathrooms ({bathrooms}) is outside the training range "
            f"[{bounds.get('bathrooms_min', 1)} - {bounds.get('bathrooms_max', 10)}]."
        )
    if locality not in locality_stats:
        warnings.append(f"Locality '{locality}' was not seen during training; the Other category is used for prediction and its benchmark where available.")

    return {
        "property_type": property_type,
        "locality": locality,
        "benchmark_locality": model_locality if model_locality in locality_stats else "Karachi (all training listings)",
        "area_sqyd": round(area_sqyd, 2),
        "bedrooms": safe_beds,
        "bathrooms": safe_baths,
        "estimated_pkr": estimate_pkr,
        "estimated_formatted": format_pkr(estimate_pkr),
        "low_pkr": low_pkr,
        "high_pkr": high_pkr,
        "low_formatted": format_pkr(low_pkr),
        "high_formatted": format_pkr(high_pkr),
        "locality_median_pkr": float(loc_info.get("median_price_pkr", 0.0)),
        "locality_median_formatted": format_pkr(float(loc_info.get("median_price_pkr", 0.0))),
        "locality_median_ppsqyd": float(loc_info.get("median_price_per_sqyd", 0.0)),
        "locality_count": int(loc_info.get("count", 0)),
        "warnings": warnings,
    }
