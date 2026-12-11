"""Central configuration: paths, constants, and the reproducibility contract.

Every notebook and the Streamlit app import from here so that the random seed,
the train/test split, and the on-disk layout are identical everywhere.
"""

from pathlib import Path

# --- Reproducibility -------------------------------------------------------
SEED = 42
TEST_SIZE = 0.20
N_SPLITS = 5          # K for K-fold
N_REPEATS = 3         # repeats for RepeatedKFold (n=1000 is small -> average noise out)

# --- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
MODELS_DIR = ARTIFACTS / "models"
FIGURES_DIR = ARTIFACTS / "figures"
RESULTS_DIR = ARTIFACTS / "results"

DATA_FILE = DATA_DIR / "Lecture04_Synthetic_Credit_Risk_Dataset.csv"

for _d in (MODELS_DIR, FIGURES_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Schema ----------------------------------------------------------------
TARGETS = ["Default_Probability", "Loss_Given_Default"]
TARGET_LABELS = {
    "Default_Probability": "PD (Probability of Default)",
    "Loss_Given_Default": "LGD (Loss Given Default)",
}
TARGET_SHORT = {"Default_Probability": "PD", "Loss_Given_Default": "LGD"}

NUMERIC_FEATURES = [f"Feature_{i}" for i in range(1, 101)]
BINARY_FEATURES = [f"Feature_{i}" for i in range(101, 201)]
ALL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES

# --- Credit-risk convention ------------------------------------------------
# Expected Loss = PD * LGD * EAD. EAD is not in the dataset, so the app lets the
# user supply it; this is the default notional used in the UI.
DEFAULT_EAD = 100_000.0
