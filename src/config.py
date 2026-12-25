"""Central configuration: paths, random seed, model settings and business assumptions."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "raw"
RAW_CSV = DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SYNTHETIC_CSV = DATA_DIR / "synthetic_telco_churn.csv"

OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Random Forest is kept shallow on purpose; depth is picked by CV from this grid.
RF_DEPTH_GRID = [4, 6, 8, 10]
RF_DEFAULT_DEPTH = 8
RF_N_ESTIMATORS = 300
RF_MIN_SAMPLES_LEAF = 10

# Business assumptions for the retention campaign.
OFFER_COST = 50.0        # $ per customer we send an offer to
SAVED_LTV = 450.0        # $ value of keeping a churner
ACCEPTANCE_RATE = 0.40   # share of targeted true churners who accept and stay

THRESHOLDS = [round(0.10 + 0.01 * i, 2) for i in range(81)]  # 0.10 .. 0.90
