"""
Shared configuration for the TRAMMGEN scripts.

All paths are relative to the repository root, so the repo can be cloned and
run anywhere:

    TRAMMGEN/
      codes/     knn_transient.py (generator), make_plots.py (figures), config.py
      data/      all input files (see README)
      outputs/   generated scenarios (written by knn_transient.py):
                 stationary/, transient/, scenario_manifest.csv;
                 and the WEAP streamflow results: WEAP_gcm/, WEAP_transient/, WEAP_stationary/
      plots/     manuscript figures (written by make_plots.py)
"""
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

# WEAP streamflow results (Figures 3c and 9): weekly WEAP exports, one CSV per node,
# for the GCM-forced, transient-scenario and stationary-scenario runs. The 1979-2019
# rows of the stationary runs are the historical reference run.
WEAP_DIRS         = {"gcm":        OUTPUT_DIR / "WEAP_gcm",
                     "transient":  OUTPUT_DIR / "WEAP_transient",
                     "stationary": OUTPUT_DIR / "WEAP_stationary"}
FLOW_NODE         = "Maipo_Las_Hualtatas"                     # Figure 9
WEAP_REF_PERIOD   = (1980, 2019)   # WEAP runs start in week 12 of 1979; that first partial year is spin-up
TOTAL_FLOW_NODES  = ["Maipo_Las_Hualtatas", "Volcan",          # Figure 3c: summed
                     "Colorado_before_Maipo", "Intermediate_Basins_BOQ-MAS-MAN"]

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
# Figure settings (make_plots.py)
# ============================================================
REF_PERIOD        = (1979, 2020)   # historical reference: the whole observed file (it runs to week 18 of 2020)
STATIONARY_PERIOD = (2020, 2099)   # generated part of the stationary series
NEAR_TERM         = (2020, 2040)
END_OF_CENTURY    = (2080, 2100)
ROLLING_YEARS     = 20             # moving-average window for Figure 3
MAX_LAG           = 10             # autocorrelation lags (weeks) for Figure 6
