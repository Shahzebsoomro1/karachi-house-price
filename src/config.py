"""
Project configuration: paths, constants, and area/price unit conversions.
"""

from pathlib import Path

# Project root directory (parent of src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CLEAN_DATA_PATH = PROCESSED_DATA_DIR / "clean_listings.csv"

# Model artifacts directory
MODELS_DIR = PROJECT_ROOT / "models"
PRICE_MODEL_PATH = MODELS_DIR / "price_model.joblib"
INTERVAL_MODELS_PATH = MODELS_DIR / "interval_models.joblib"
LOCALITY_STATS_PATH = MODELS_DIR / "locality_stats.json"
MODEL_META_PATH = MODELS_DIR / "model_meta.json"

# Reports & figures directories
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SCREENSHOTS_DIR = FIGURES_DIR / "screenshots"
COLUMN_INVENTORY_PATH = REPORTS_DIR / "column_inventory.csv"
CLEANING_LOG_PATH = REPORTS_DIR / "cleaning_log.csv"
METRICS_PATH = REPORTS_DIR / "metrics.json"
MODEL_COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
BEST_PARAMS_PATH = REPORTS_DIR / "best_params.json"
DATASET_SOURCE_PATH = REPORTS_DIR / "dataset_source.md"

# Reproducibility seed
RANDOM_STATE = 42

# Pakistani currency conversion constants (in PKR)
LAKH = 100_000
CRORE = 10_000_000
THOUSAND = 1_000
MILLION = 1_000_000
ARAB = 1_000_000_000

# Area conversion constants (Zameen.com convention)
# 1 sq yd = 9 sq ft
# 1 marla = 272.25 sq ft (standard Zameen.com marla)
# 1 kanal = 20 marla = 5445 sq ft
SQFT_PER_SQYD = 9.0
SQFT_PER_MARLA = 272.25
MARLAS_PER_KANAL = 20.0
SQFT_PER_KANAL = SQFT_PER_MARLA * MARLAS_PER_KANAL  # 5445.0

SQYD_PER_MARLA = SQFT_PER_MARLA / SQFT_PER_SQYD    # 30.25
SQYD_PER_KANAL = SQFT_PER_KANAL / SQFT_PER_SQYD    # 605.0
