"""Paths and explicitly assumed costs for the teaching project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / 'data' / 'credit_default.csv'
MODEL_FILE = ROOT / 'models' / 'credit_risk.joblib'
REPORT_DIR = ROOT / 'reports'
SEED = 42

# These are illustrative cost units, not measured bank losses.
COST_FALSE_POSITIVE = 10_000
COST_FALSE_NEGATIVE = 50_000

# Simplified teaching assumption: exposure equals the recorded credit limit.
LOSS_GIVEN_DEFAULT = 0.60

# Display conversion only. Fixed 7 Dec 2026 reference; not a live FX feed.
INR_PER_TWD = 2.81

