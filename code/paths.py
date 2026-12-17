"""Central path definitions for the standalone reproducibility repository."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
SOURCE_TABLES = DATA_DIR / "source_tables"
RESULTS_DIR = DATA_DIR / "results"
OUTPUTS_DIR = REPO_ROOT / "outputs"
FIGURES_OUT = OUTPUTS_DIR / "figures"
TABLES_OUT = OUTPUTS_DIR / "tables"
MODELS_OUT = OUTPUTS_DIR / "models"
