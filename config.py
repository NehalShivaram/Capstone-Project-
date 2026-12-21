"""Shared settings for Sprint 2 (26 Oct - 9 Nov 2026).

Project: Optimising Bank Marketing Campaigns Through Customer Conversion
and Contact Strategy Analysis.
"""
from pathlib import Path

try:
    ROOT = Path(__file__).resolve().parent
except NameError:          # running inside a notebook cell
    ROOT = Path.cwd()
RAW_CSV = ROOT / "data" / "raw" / "bank-full.csv"   # UCI Bank Marketing (semicolon separated)
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs"
for _d in (PROC_DIR, OUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42
TARGET = "y"

# duration is only known after a call ends, so it is NEVER a model feature.
# It stays in the saved split files so the Sprint 3 benchmark model can use it.
LEAKY_COLUMNS = ["duration"]

# Metric settings used in the progress report table
PRECISION_TARGET = 0.40   # "recall at fixed precision" uses this precision
RECALL_TARGET = 0.80      # "calls saved" = calls avoided while still catching 80% of subscribers

# Feature groups AFTER feature engineering (see data_prep.engineer)
CAP_BALANCE = ["balance"]                                     # winsorised at 1% / 99%
CAP_COUNTS = ["campaign", "previous", "contact_intensity"]    # winsorised at 99%
NUMERIC_PLAIN = ["age", "day"]
CATEGORICAL = [
    "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "poutcome", "recency_band", "season", "age_band",
]
BINARY = ["previously_contacted", "has_negative_balance"]

FEATURES = CAP_BALANCE + CAP_COUNTS + NUMERIC_PLAIN + CATEGORICAL + BINARY
