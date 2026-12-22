"""
KNN transient scenario generator (TRAMMGEN)
======================================================================================
Generates 108 transient precipitation/temperature scenarios:

    9 GCMs x 4 SSPs  =  36 climate-change trajectories
    x 3 independent stationary KNN base series per trajectory  =  108 scenarios

Each of the 108 scenarios is built from its OWN independently-sampled
stationary KNN base series -- no stationary series is reused across
scenarios. Internal (weather) variability is independently resampled
for every one of the 108 scenarios.

Stationary series: block KNN resampling of the 1979-2019 weekly record (all sites
jointly), rescaled to the observed weekly mean and std. Transient series: each
stationary series is forced with its GCM/SSP's 21-year moving-window MVA change
factors (mean delta + std ratio; precipitation in log space).

INPUTS (under data/, see config.py):
  data/hist/MPC_Catchment_tm_1979-2019_week.csv, data/hist/MPC_Catchment_pp_1979-2019_week.csv
  data/gcm/Tprom_semanal_{model}_{ssp}.csv, data/gcm/PP_semanal_{model}_{ssp}.csv

OUTPUTS (under outputs/):
  stationary/temp_stationary_scenNNN_1979_2099.csv, stationary/precip_stationary_scenNNN_1979_2099.csv
      108 files each. NNN = 001..108, global scenario id.
  transient/temp_transient_{model}_{ssp}_scenNN_1979_2099.csv, transient/precip_transient_...
      108 files each (36 combos x 3 replicates). NN = 01..03, replicate within that combo.
  scenario_manifest.csv
      Links each transient scenario to its stationary base series.

Usage (from the repository root):
    python codes/knn_transient.py

Figures are made separately with codes/make_plots.py.
"""
import warnings

import numpy as np
import pandas as pd

from config import (
    REFERENCE_TEMP_FILE, REFERENCE_PRECIP_FILE, GCM_DIR, OUTPUT_DIR, STATIONARY_DIR, TRANSIENT_DIR,
    MODELS, EXPERIMENTS, RANDOM_SEED, N_REPLICATES_PER_COMBO, N_STATIONARY_TOTAL,
    n_neighbors, block_max,
    BASELINE_START, BASELINE_END, HALF_WINDOW, T_STATIONARY, TARGET_YEARS, T_OUT,
    PRECIP_LOG_EPS, STD_RATIO_CAP, STD_RATIO_FLOOR,
)

np.seterr(invalid="ignore")
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*invalid value.*divide.*")

# ============================================================
# PART A -- KNN stationary generator
# ============================================================

def load_data(temp_file, precip_file):
    temp_data   = pd.read_csv(temp_file)
    precip_data = pd.read_csv(precip_file)
    if not (temp_data[['year', 'week']] == precip_data[['year', 'week']]).all().all():
        raise ValueError("Temp/precip files must have matching year/week columns.")
    if temp_data.columns.tolist() != precip_data.columns.tolist():
        raise ValueError("Temp/precip reference files must have the same site columns in the same order.")
    years         = temp_data['year'].values
    weeks         = temp_data['week'].values
    temp_values   = temp_data.drop(columns=['year', 'week']).values
    precip_values = precip_data.drop(columns=['year', 'week']).values
    site_names    = temp_data.columns[2:].tolist()
    return years, weeks, temp_values, precip_values, site_names


def knn_sample(prev_temp, prev_precip, temp_values, precip_values,
               week_constraint, weeks_all, expected_next_week, n_neighbors=10):
    """Pick the historical week that follows one of the k nearest neighbours of the
    previous synthetic week (temperature and precipitation at all sites, standardized).
    Returns the row index of the successor week in the historical record."""
    week_indices = np.where(week_constraint)[0]
    if week_indices.size == 0:
        raise ValueError("week_constraint selected 0 rows; cannot sample.")
    nHist = temp_values.shape[0]

    # Candidates: historical rows of the previous week whose successor is the expected next week
    succ = week_indices + 1
    in_bounds = succ < nHist
    week_indices_ib = week_indices[in_bounds]
    succ_ib = succ[in_bounds]
    valid_week = (weeks_all[succ_ib] == expected_next_week)
    week_indices_valid = week_indices_ib[valid_week]

    # Fallback 1: widen to +/- 1 week
    if week_indices_valid.size == 0:
        prev_weeks_present = np.unique(weeks_all[week_indices])
        if prev_weeks_present.size > 0:
            prev_week  = int(prev_weeks_present[0])
            prev_minus = 52 if prev_week == 1  else (prev_week - 1)
            prev_plus  = 1  if prev_week == 52 else (prev_week + 1)
            next_minus = 52 if expected_next_week == 1  else (expected_next_week - 1)
            next_plus  = 1  if expected_next_week == 52 else (expected_next_week + 1)
            widened_mask = ((weeks_all == prev_minus) | (weeks_all == prev_week) | (weeks_all == prev_plus))
            widened_idx = np.where(widened_mask)[0]
            succ2 = widened_idx + 1
            inb2 = succ2 < nHist
            widened_idx_ib = widened_idx[inb2]
            succ2_ib = succ2[inb2]
            ok2 = ((weeks_all[succ2_ib] == next_minus) | (weeks_all[succ2_ib] == expected_next_week) | (weeks_all[succ2_ib] == next_plus))
            week_indices_valid = widened_idx_ib[ok2]

    # Fallback 2: any historical row of the expected week
    if week_indices_valid.size == 0:
        candidates = np.where(weeks_all == expected_next_week)[0]
        if candidates.size == 0:
            raise ValueError(f"No rows found for expected_next_week={expected_next_week}")
        return int(np.random.choice(candidates))

    ft = temp_values[week_indices_valid]
    fp = precip_values[week_indices_valid]

    eps = 1e-8
    temp_mean = ft.mean(axis=0); temp_std = ft.std(axis=0); temp_std = np.where(temp_std == 0, eps, temp_std)
    precip_mean = fp.mean(axis=0); precip_std = fp.std(axis=0); precip_std = np.where(precip_std == 0, eps, precip_std)

    z = np.hstack([(ft - temp_mean) / temp_std, (fp - precip_mean) / precip_std])
    x = np.hstack([(np.asarray(prev_temp) - temp_mean) / temp_std, (np.asarray(prev_precip) - precip_mean) / precip_std])
    dist = np.linalg.norm(z - x, axis=1)

    # Rank-weighted (1/rank) choice among the k nearest neighbours
    k = min(n_neighbors, week_indices_valid.size)
    nn_sub = np.argsort(dist)[:k]
    ranks = np.arange(1, k + 1, dtype=float)
    weights = 1.0 / ranks; weights /= weights.sum()
    j_sub = np.random.choice(nn_sub, p=weights)
    return int(week_indices_valid[j_sub] + 1)


def generate_stochastic_series_block(weeks_all, temp_values, precip_values, N, T,
                                      n_neighbors=10, block_max=12):
    """N stationary series of T years (52 weeks each): KNN choice of a historical
    starting week, then a block of 1..block_max consecutive historical weeks
    (length drawn with probability proportional to 1/length)."""
    total_steps = T * 52
    nHist = temp_values.shape[0]
    week1_idx = np.where(weeks_all == 1)[0]
    if week1_idx.size == 0:
        raise ValueError("No week==1 rows found.")

    def sample_block_len(Lmax):
        if Lmax <= 1:
            return 1
        lens = np.arange(1, Lmax + 1, dtype=int)
        probs = 1.0 / lens.astype(float); probs /= probs.sum()
        return int(np.random.choice(lens, p=probs))

    stochastic_temp_series = []
    stochastic_precip_series = []

    for scen_i in range(N):
        start = int(np.random.choice(week1_idx))   # random historical week 1 to start from
        temp_series = [temp_values[start]]
        precip_series = [precip_values[start]]
        t = 1

        while t < total_steps:
            current_week = (t % 52) + 1
            prev_week = 52 if current_week == 1 else (current_week - 1)
            start_index = knn_sample(prev_temp=temp_series[-1], prev_precip=precip_series[-1],
                                      temp_values=temp_values, precip_values=precip_values,
                                      week_constraint=(weeks_all == prev_week), weeks_all=weeks_all,
                                      expected_next_week=current_week, n_neighbors=n_neighbors)

            Lmax_hist = nHist - start_index
            Lmax_syn = total_steps - t
            Lmax = int(min(block_max, Lmax_hist, Lmax_syn))

            if Lmax <= 0:
                candidates = np.where(weeks_all == current_week)[0]
                if candidates.size == 0:
                    warnings.warn(f"No candidates for week {current_week} at t={t}; terminating early.", RuntimeWarning, stacklevel=2)
                    break
                start_index = int(np.random.choice(candidates))
                Lmax_hist = nHist - start_index
                Lmax = int(min(block_max, Lmax_hist, Lmax_syn))
                if Lmax <= 0:
                    warnings.warn(f"Lmax still 0 after fallback at t={t}; terminating early.", RuntimeWarning, stacklevel=2)
                    break

            block_len = sample_block_len(Lmax)
            temp_series.extend(temp_values[start_index:start_index + block_len])
            precip_series.extend(precip_values[start_index:start_index + block_len])
            t += block_len

        stochastic_temp_series.append(np.array(temp_series))
        stochastic_precip_series.append(np.array(precip_series))
        print(f"    stationary scenario {scen_i + 1}/{N} generated ({len(temp_series)} weeks)")

    return np.array(stochastic_temp_series), np.array(stochastic_precip_series)


def rescale_series(stochastic_series, target_values, weeks_all, N):
    rescaled_series = []
    weeks_all = np.asarray(weeks_all)
    for n in range(N):
        series = stochastic_series[n]
        rescaled = np.copy(series)
        weeks_syn = (np.arange(len(series)) % 52) + 1
        for w in np.unique(weeks_all):
            target_mask = (weeks_all == w)
            target_mean = target_values[target_mask].mean(axis=0)
            target_std  = target_values[target_mask].std(axis=0)
            series_mask = (weeks_syn == w)
            series_mean = series[series_mask].mean(axis=0)
            series_std  = series[series_mask].std(axis=0)
            good = series_std > 0
            rescaled[series_mask] = target_mean
            if np.any(good):
                vals = rescaled[series_mask]
                vals[:, good] = (
                    target_mean[good]
                    + ((series[series_mask][:, good] - series_mean[good]) / series_std[good]) * target_std[good]
                )
                rescaled[series_mask] = vals
        rescaled_series.append(rescaled)
    return np.array(rescaled_series)

# ============================================================
# PART B -- GCM delta-forcing signal + application
# ============================================================

def load_gcm_weekly(temp_gcm_file, precip_gcm_file):
    temp_df   = pd.read_csv(temp_gcm_file)
    precip_df = pd.read_csv(precip_gcm_file)
    if not (temp_df[['year', 'week']] == precip_df[['year', 'week']]).all().all():
        raise ValueError(f"GCM temp/precip files must align in year/week:\n{temp_gcm_file}\n{precip_gcm_file}")
    if temp_df.columns.tolist() != precip_df.columns.tolist():
        raise ValueError(f"GCM temp/precip files must have the same site columns in the same order:\n"
                         f"{temp_gcm_file}\n{precip_gcm_file}")
    years = temp_df['year'].to_numpy()
    weeks = temp_df['week'].to_numpy()
    temp = temp_df.iloc[:, 2:].to_numpy()
    precip = precip_df.iloc[:, 2:].to_numpy()
    site_names = temp_df.columns[2:].tolist()
    return years, weeks, temp, precip, site_names


def weekly_climatology(values, years, weeks, year_mask):
    out = np.zeros((52, values.shape[1]))
    for w in range(1, 53):
        mask = (weeks == w) & year_mask
        if not np.any(mask):
            raise ValueError(f"No data for week {w} in selected period.")
        out[w - 1, :] = values[mask].mean(axis=0)
    return out


def weekly_climatology_mean_std(values, years, weeks, year_mask):
    """Per (week, site): mean AND std across the years selected by year_mask."""
    out_mean = np.zeros((52, values.shape[1]))
    out_std = np.zeros((52, values.shape[1]))
    for w in range(1, 53):
        mask = (weeks == w) & year_mask
        if not np.any(mask):
            raise ValueError(f"No data for week {w} in selected period.")
        vals = values[mask]
        out_mean[w - 1, :] = vals.mean(axis=0)
        out_std[w - 1, :] = vals.std(axis=0)
    return out_mean, out_std


def moving_window_weekly_signal_mva(gcm_years, gcm_weeks, gcm_temp, gcm_precip,
                                     baseline_start, baseline_end, target_years,
                                     half_window=10, precip_log_eps=PRECIP_LOG_EPS):
    """MVA (Mean and Variance Adjustment) change-factor vectors: a mean delta AND a
    std ratio, computed from the GCM's 21-year moving-window climatology, for both
    temperature and precipitation."""
    baseline_mask = (gcm_years >= baseline_start) & (gcm_years <= baseline_end)
    if not np.any(baseline_mask):
        raise ValueError(f"No GCM data found in baseline period {baseline_start}-{baseline_end}.")

    temp_base_mean, temp_base_std = weekly_climatology_mean_std(gcm_temp, gcm_years, gcm_weeks, baseline_mask)
    log_precip = np.log(np.maximum(gcm_precip, 0.0) + precip_log_eps)
    logp_base_mean, logp_base_std = weekly_climatology_mean_std(log_precip, gcm_years, gcm_weeks, baseline_mask)

    nY = len(target_years)
    nL = gcm_temp.shape[1]
    temp_win_mean = np.zeros((nY, 52, nL)); temp_win_std = np.zeros((nY, 52, nL))
    logp_win_mean = np.zeros((nY, 52, nL)); logp_win_std = np.zeros((nY, 52, nL))

    for i, y in enumerate(target_years):
        win_mask = (gcm_years >= y - half_window) & (gcm_years <= y + half_window)
        if not np.any(win_mask):
            raise ValueError(f"No GCM data found in moving window around year {y}.")
        tm, ts = weekly_climatology_mean_std(gcm_temp, gcm_years, gcm_weeks, win_mask)
        temp_win_mean[i] = tm; temp_win_std[i] = ts
        lm, ls = weekly_climatology_mean_std(log_precip, gcm_years, gcm_weeks, win_mask)
        logp_win_mean[i] = lm; logp_win_std[i] = ls

    temp_delta = temp_win_mean - temp_base_mean[None, :, :]
    temp_std_ratio = temp_win_std / np.maximum(temp_base_std[None, :, :], 1e-6)
    logp_delta = logp_win_mean - logp_base_mean[None, :, :]
    logp_std_ratio = logp_win_std / np.maximum(logp_base_std[None, :, :], 1e-6)

    return temp_delta, temp_std_ratio, logp_delta, logp_std_ratio


def apply_transient_signal_mva(temp_knn, precip_knn, temp_delta, temp_std_ratio,
                                logp_delta, logp_std_ratio, hist_temp_mean, hist_logp_mean,
                                target_years, precip_log_eps=PRECIP_LOG_EPS,
                                std_ratio_cap=STD_RATIO_CAP, std_ratio_floor=STD_RATIO_FLOOR):
    """Apply change-factor vectors."""
    N, T_knn, L = temp_knn.shape
    n_target_years = len(target_years)
    T_out = n_target_years * 52
    if T_knn < T_out:
        raise ValueError(f"k-NN scenarios shorter than transient horizon: T_knn={T_knn}, need {T_out}.")

    temp_base = temp_knn[:, :T_out, :].reshape(N, n_target_years, 52, L)
    precip_base = precip_knn[:, :T_out, :].reshape(N, n_target_years, 52, L)

    std_ratio_t = np.clip(temp_std_ratio, std_ratio_floor, std_ratio_cap)
    hist_temp_mean_b = hist_temp_mean[None, None, :, :]
    temp_out = hist_temp_mean_b + (temp_base - hist_temp_mean_b) * std_ratio_t[None, :, :, :] + temp_delta[None, :, :, :]

    log_base = np.log(np.maximum(precip_base, 0.0) + precip_log_eps)
    std_ratio_p = np.clip(logp_std_ratio, std_ratio_floor, std_ratio_cap)
    hist_logp_mean_b = hist_logp_mean[None, None, :, :]
    log_out = hist_logp_mean_b + (log_base - hist_logp_mean_b) * std_ratio_p[None, :, :, :] + logp_delta[None, :, :, :]
    precip_out = np.maximum(np.exp(log_out) - precip_log_eps, 0.0)

    return temp_out.reshape(N, T_out, L), precip_out.reshape(N, T_out, L)


# ============================================================
# PART C -- CSV formatting for WEAP compatibility
# ============================================================

def append_hist_to_transient_week(obs_df, transient_df, end_hist):
    df_obs = obs_df[obs_df.year <= end_hist].copy()
    df_trans = transient_df[transient_df.year > end_hist].copy()
    return pd.concat([df_obs, df_trans], axis=0, ignore_index=True)


def scenario_array_to_weekly_df(arr_2d, years_out, site_names):
    arr_2d = np.asarray(arr_2d)
    n_weeks, n_sites = arr_2d.shape
    n_years = len(years_out)
    expected_weeks = n_years * 52
    if n_weeks != expected_weeks:
        raise ValueError(f"Scenario length mismatch: got {n_weeks} weeks, expected {expected_weeks}")
    year_col = np.repeat(years_out, 52)
    week_col = np.tile(np.arange(1, 53), n_years)
    df = pd.DataFrame(arr_2d, columns=site_names)
    df.insert(0, "week", week_col)
    df.insert(0, "year", year_col)
    return df

# ============================================================
# RUN
# ============================================================

def main():
    STATIONARY_DIR.mkdir(parents=True, exist_ok=True)
    TRANSIENT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Config check: {len(MODELS)} models x {len(EXPERIMENTS)} ssps x "
          f"{N_REPLICATES_PER_COMBO} replicates = {N_STATIONARY_TOTAL} scenarios "
          f"(target: 108) -> {'OK' if N_STATIONARY_TOTAL == 108 else 'MISMATCH -- check MODELS/EXPERIMENTS lists'}")

    print("\nLoading historical reference and GCM pairs ...")
    years, weeks_all, temp_values, precip_values, site_names = load_data(REFERENCE_TEMP_FILE, REFERENCE_PRECIP_FILE)
    temp_values_K = temp_values + 273.15   # internal convention carried over from prior scripts;
                                            # converted back to the reference's own units on write-out below
    obs_temp   = pd.read_csv(REFERENCE_TEMP_FILE)
    obs_precip = pd.read_csv(REFERENCE_PRECIP_FILE)

    combos = [(m, s) for m in MODELS for s in EXPERIMENTS]
    assert len(combos) * N_REPLICATES_PER_COMBO == N_STATIONARY_TOTAL

    print(f"\nGenerating all {N_STATIONARY_TOTAL} stationary KNN base series "
          f"(seed={RANDOM_SEED}, single call, independently drawn) ...")
    np.random.seed(RANDOM_SEED)
    raw_temp, raw_precip = generate_stochastic_series_block(
        weeks_all=weeks_all, temp_values=temp_values_K, precip_values=precip_values,
        N=N_STATIONARY_TOTAL, T=T_STATIONARY, n_neighbors=n_neighbors, block_max=block_max,
    )
    stationary_temp = rescale_series(raw_temp, temp_values_K, weeks_all, N_STATIONARY_TOTAL)
    stationary_precip = rescale_series(raw_precip, precip_values, weeks_all, N_STATIONARY_TOTAL)

    if stationary_temp.shape[1] < T_OUT or stationary_precip.shape[1] < T_OUT:
        raise RuntimeError(f"Stationary series shorter than target horizon "
                            f"(got {stationary_precip.shape[1]}, need {T_OUT}).")
    stationary_temp = stationary_temp[:, :T_OUT, :]
    stationary_precip = stationary_precip[:, :T_OUT, :]

    print(f"\nWriting {N_STATIONARY_TOTAL} stationary (unforced) CSV pairs to {STATIONARY_DIR} ...")
    for gid in range(N_STATIONARY_TOTAL):
        temp_df_future = scenario_array_to_weekly_df(stationary_temp[gid] - 273.15, TARGET_YEARS, site_names)
        precip_df_future = scenario_array_to_weekly_df(stationary_precip[gid], TARGET_YEARS, site_names)
        temp_df_full = append_hist_to_transient_week(obs_temp, temp_df_future, BASELINE_END)
        precip_df_full = append_hist_to_transient_week(obs_precip, precip_df_future, BASELINE_END)
        temp_df_full.to_csv(STATIONARY_DIR / f"temp_stationary_scen{gid+1:03d}_1979_2099.csv", index=False)
        precip_df_full.to_csv(STATIONARY_DIR / f"precip_stationary_scen{gid+1:03d}_1979_2099.csv", index=False)
        if (gid + 1) % 20 == 0 or gid + 1 == N_STATIONARY_TOTAL:
            print(f"  {gid + 1}/{N_STATIONARY_TOTAL} stationary pairs written")

    print("\nComputing historical per-week-per-site mean anchors for MVA transform ...")
    hist_full_mask = np.ones_like(years, dtype=bool)  # years/weeks_all already span exactly REFERENCE_YEARS
    hist_temp_mean = weekly_climatology(temp_values_K, years, weeks_all, hist_full_mask)
    hist_log_precip = np.log(np.maximum(precip_values, 0.0) + PRECIP_LOG_EPS)
    hist_logp_mean = weekly_climatology(hist_log_precip, years, weeks_all, hist_full_mask)

    print("\nForcing each combo's 3 assigned stationary bases with that GCM/SSP's MVA change-factor vector "
          "(mean delta + std ratio; precip in log-space) ...")
    manifest_rows = []
    for ci, (model, ssp) in enumerate(combos):
        idxs = list(range(ci * N_REPLICATES_PER_COMBO, (ci + 1) * N_REPLICATES_PER_COMBO))
        temp_path = GCM_DIR / f"Tprom_semanal_{model}_{ssp}.csv"
        precip_path = GCM_DIR / f"PP_semanal_{model}_{ssp}.csv"
        if not temp_path.exists() or not precip_path.exists():
            warnings.warn(f"Missing GCM files for {model}/{ssp}; skipping this combo "
                          f"(stationary scenarios {[i+1 for i in idxs]} were still written above).",
                          RuntimeWarning, stacklevel=2)
            continue

        gcm_years_m, gcm_weeks_m, gcm_temp_m, gcm_precip_m, gcm_sites = load_gcm_weekly(temp_path, precip_path)
        # Change factors are applied by column position, so GCM sites must match the reference exactly.
        if gcm_sites != site_names:
            raise ValueError(f"Site columns in {temp_path.name} do not match the reference files "
                             f"(same names in the same order are required).")

        temp_delta, temp_std_ratio, logp_delta, logp_std_ratio = moving_window_weekly_signal_mva(
            gcm_years_m, gcm_weeks_m, gcm_temp_m, gcm_precip_m,
            baseline_start=BASELINE_START, baseline_end=BASELINE_END,
            target_years=TARGET_YEARS, half_window=HALF_WINDOW,
        )

        temp_knn_sub = stationary_temp[idxs]
        precip_knn_sub = stationary_precip[idxs]
        temp_transient, precip_transient = apply_transient_signal_mva(
            temp_knn=temp_knn_sub, precip_knn=precip_knn_sub,
            temp_delta=temp_delta, temp_std_ratio=temp_std_ratio,
            logp_delta=logp_delta, logp_std_ratio=logp_std_ratio,
            hist_temp_mean=hist_temp_mean, hist_logp_mean=hist_logp_mean,
            target_years=TARGET_YEARS,
        )

        for r in range(N_REPLICATES_PER_COMBO):
            gid = idxs[r]
            temp_df_future = scenario_array_to_weekly_df(temp_transient[r] - 273.15, TARGET_YEARS, site_names)
            precip_df_future = scenario_array_to_weekly_df(precip_transient[r], TARGET_YEARS, site_names)
            temp_df_full = append_hist_to_transient_week(obs_temp, temp_df_future, BASELINE_END)
            precip_df_full = append_hist_to_transient_week(obs_precip, precip_df_future, BASELINE_END)

            temp_out = TRANSIENT_DIR / f"temp_transient_{model}_{ssp}_scen{r+1:02d}_1979_2099.csv"
            precip_out = TRANSIENT_DIR / f"precip_transient_{model}_{ssp}_scen{r+1:02d}_1979_2099.csv"
            temp_df_full.to_csv(temp_out, index=False)
            precip_df_full.to_csv(precip_out, index=False)

            manifest_rows.append(dict(
                model=model, ssp=ssp, replicate=r + 1,
                global_stationary_id=gid + 1,
                stationary_temp_file=f"temp_stationary_scen{gid+1:03d}_1979_2099.csv",
                stationary_precip_file=f"precip_stationary_scen{gid+1:03d}_1979_2099.csv",
                transient_temp_file=temp_out.name,
                transient_precip_file=precip_out.name,
                random_seed=RANDOM_SEED,
            ))
        print(f"  [{ci+1}/{len(combos)}] {model}/{ssp}: wrote replicates {[r+1 for r in range(N_REPLICATES_PER_COMBO)]} "
              f"(stationary ids {[i+1 for i in idxs]})")

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(OUTPUT_DIR / "scenario_manifest.csv", index=False)
    print(f"\nWrote manifest for {len(manifest_df)} transient scenarios to "
          f"{OUTPUT_DIR / 'scenario_manifest.csv'}")
    print("\nDone. Make the figures with:  python codes/make_plots.py")


if __name__ == "__main__":
    main()
