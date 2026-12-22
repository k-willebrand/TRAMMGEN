"""
Shared configuration for the TRAMMGEN scripts.

All paths are relative to the repository root, so the repo can be cloned and
run anywhere:

    TRAMMGEN/
      codes/     knn_transient.py (generator), make_plots.py (figures), config.py
      data/      all input files (see README)
      outputs/   generated scenarios (written by knn_transient.py):
                 stationary/, transient/, scenario_manifest.csv
      plots/     manuscript figures (written by make_plots.py)
"""
import re
from pathlib import Path

import numpy as np

# ============================================================
# Paths
# ============================================================
REPO_ROOT  = Path(__file__).resolve().parents[1]
DATA_DIR   = REPO_ROOT / "data"
OUTPUT_DIR     = REPO_ROOT / "outputs"
STATIONARY_DIR = OUTPUT_DIR / "stationary"   # 108 unforced KNN base series
TRANSIENT_DIR  = OUTPUT_DIR / "transient"    # 108 GCM/SSP-forced scenarios
PLOT_DIR   = REPO_ROOT / "plots"

# Historical (observed) weekly catchment series, 1979-2019
REFERENCE_DIR         = DATA_DIR / "hist"
REFERENCE_TEMP_FILE   = REFERENCE_DIR / "MPC_Catchment_tm_1979-2019_week.csv"
REFERENCE_PRECIP_FILE = REFERENCE_DIR / "MPC_Catchment_pp_1979-2019_week.csv"
REFERENCE_YEARS = (1979, 2019)

# Weekly GCM series: Tprom_semanal_{model}_{ssp}.csv and PP_semanal_{model}_{ssp}.csv
GCM_DIR = DATA_DIR / "gcm"

# WEAP node shapefile (only needed for the distance-decay figure)
SHP_DIR       = DATA_DIR / "shp"
NODES_SHP     = SHP_DIR / "WEAPNode.shp"
SITE_ID_FIELD = "Name"

# ============================================================
# Ensemble design
# ============================================================
MODELS = [
    "ACCESS-CM2", "CNRM-CM6-1", "INM-CM4-8", "INM-CM5-0",
    "MIROC6", "MIROC-ES2L", "MPI-ESM1-2-LR", "MRI-ESM2-0", "NorESM2-MM",
]
EXPERIMENTS = ["ssp126", "ssp245", "ssp370", "ssp585"]

RANDOM_SEED = 42
N_REPLICATES_PER_COMBO = 3
N_STATIONARY_TOTAL = len(MODELS) * len(EXPERIMENTS) * N_REPLICATES_PER_COMBO  # = 108

# ============================================================
# KNN parameters
# ============================================================
n_neighbors = 10   # k nearest neighbours; chosen with probability proportional to 1/rank
block_max   = 12   # max block length (weeks); lengths 1..12 drawn with probability proportional to 1/length

# ============================================================
# Transient (MVA change-factor) parameters
# ============================================================
BASELINE_START    = 1979
BASELINE_END      = 2019
HALF_WINDOW       = 10      # 21-year moving window
TARGET_YEAR_START = 2020
T_STATIONARY      = 80      # 2020-2099 inclusive
TARGET_YEARS      = np.arange(TARGET_YEAR_START, TARGET_YEAR_START + T_STATIONARY)
T_OUT             = T_STATIONARY * 52
PRECIP_LOG_EPS    = 1.0     # mm, avoids log(0)
STD_RATIO_CAP     = 5.0
STD_RATIO_FLOOR   = 0.2

# ============================================================
# File-name patterns
# ============================================================
GCM_TEMP_RE   = re.compile(r"^Tprom_semanal_(.+?)_(ssp\d+)\.csv$", re.IGNORECASE)
GCM_PRECIP_RE = re.compile(r"^PP_semanal_(.+?)_(ssp\d+)\.csv$", re.IGNORECASE)
KNN_TEMP_RE   = re.compile(r"^temp_transient_(.+?)_(ssp\d+)_scen(\d+)_\d+_\d+\.csv$",   re.IGNORECASE)
KNN_PRECIP_RE = re.compile(r"^precip_transient_(.+?)_(ssp\d+)_scen(\d+)_\d+_\d+\.csv$", re.IGNORECASE)

# ============================================================
# Figure settings
# ============================================================
PERIODS = [
    ("Start (2020-2040)", 2020, 2040),
    ("Mid (2050-2070)",   2050, 2070),
    ("End (2080-2100)",   2080, 2100),
]
N_KNN_SCENARIOS_FOR_PLOTS = N_REPLICATES_PER_COMBO  # transient replicates per GCM/SSP shown in figures
