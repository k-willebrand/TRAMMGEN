"""
Manuscript figures: GCMs vs KNN transient scenarios (TRAMMGEN)
======================================================================================
Reads the GCM series in data/gcm/ and the transient scenarios that
knn_transient.py wrote to outputs/transient/, and saves the figures to plots/.

Figures:
  1  mean_spatial_corr_6panel_Tprom.png   cross-site temperature correlation
  2  mean_spatial_corr_6panel_PP.png      cross-site precipitation correlation
  3  monthly_tp_corr_boxplots.png         monthly T-P spatial correlation
  4  diff_spatial_corr_3panel_Tprom.png   GCMs minus KNN temperature correlation
  5  seasonal_kde_all_{temp,precip}.png   distance-decay KDE (needs geopandas, seaborn,
                                          scipy and data/shp/WEAPNode.shp)

Usage (from the repository root, after running codes/knn_transient.py):
    python codes/make_plots.py                 # figures 1-4
    python codes/make_plots.py --figures 1 5   # only figures 1 and 5
    python codes/make_plots.py --all           # figures 1-5
"""
import argparse
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    GCM_DIR, TRANSIENT_DIR, PLOT_DIR, NODES_SHP, SITE_ID_FIELD,
    MODELS, EXPERIMENTS, PERIODS, N_KNN_SCENARIOS_FOR_PLOTS,
    GCM_TEMP_RE, GCM_PRECIP_RE, KNN_TEMP_RE, KNN_PRECIP_RE,
)

# Constant series give NaN correlations, which are dropped downstream; silence those warnings.
np.seterr(invalid="ignore")
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*invalid value.*divide.*")

# ============================================================
# File discovery and reading helpers
# ============================================================

def list_gcm_files(var):
    """GCM files for the models and SSPs in config.py only."""
    pattern = GCM_TEMP_RE if var == "temp" else GCM_PRECIP_RE
    prefix  = "Tprom_semanal_" if var == "temp" else "PP_semanal_"
    files = []
    for p in GCM_DIR.glob(f"{prefix}*_ssp*.csv"):
        m = pattern.match(p.name)
        if m and m.group(1) in MODELS and m.group(2).lower() in EXPERIMENTS:
            files.append(p)
    return sorted(files, key=lambda p: p.name)


def list_knn_files(var):
    pattern = KNN_TEMP_RE if var == "temp" else KNN_PRECIP_RE
    prefix  = "temp_transient_" if var == "temp" else "precip_transient_"
    groups = defaultdict(list)
    for p in TRANSIENT_DIR.glob(f"{prefix}*_ssp*_scen*.csv"):
        m = pattern.match(p.name)
        if m:
            model, ssp, scen_n = m.group(1), m.group(2), int(m.group(3))
            groups[(model, ssp)].append((scen_n, p))
    files = []
    for key in sorted(groups.keys()):
        gf = sorted(groups[key], key=lambda x: x[0])[:N_KNN_SCENARIOS_FOR_PLOTS]
        files.extend(p for _, p in gf)
    if not files:
        raise FileNotFoundError(f"No transient scenarios found in {TRANSIENT_DIR}. "
                                f"Run codes/knn_transient.py first.")
    return sorted(files, key=lambda p: p.name)


def safe_read_csv(path):
    try:
        if path.stat().st_size == 0:
            print(f"  WARNING: skipping empty file {path.name}")
            return None
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, OSError) as e:
        print(f"  WARNING: skipping unreadable file {path.name} ({e})")
        return None


def iso_week_to_datetime(year, week):
    y = year.astype(int).astype(str)
    w = week.astype(int).astype(str).str.zfill(2)
    return pd.to_datetime(y + "-" + w + "-1", format="%G-%V-%u", errors="coerce")


def load_weekly_climate_csv(path):
    df = pd.read_csv(path)
    if not {"year", "week"}.issubset(df.columns):
        raise KeyError(f"{path.name} must contain 'year' and 'week' columns")
    df["date"] = pd.to_datetime(df["year"].astype(str) + "-W" + df["week"].astype(str) + "-1", format="%G-W%V-%u")
    df = df.drop(columns=["year", "week"]).set_index("date").sort_index()
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.loc[:, ~df.columns.astype(str).str.contains(r"^Unnamed", regex=True)]
    df.columns = df.columns.astype(str)
    return df


def read_location_cols(path):
    return [c for c in pd.read_csv(path, nrows=0).columns if c not in {"year", "week"}]


def common_locations(file_lists):
    loc_sets = [set(read_location_cols(lst[0])) for lst in file_lists if lst]
    return sorted(set.intersection(*loc_sets)) if loc_sets else []

# ============================================================
# Figures 1 and 2 -- spatial-correlation heatmaps
# ============================================================

def _spatial_corr_heatmaps(var, title, out_name):
    gcm_files = list_gcm_files(var)
    knn_files = list_knn_files(var)
    common_locs = common_locations([gcm_files, knn_files])
    print(f"GCM: {len(gcm_files)}  KNN: {len(knn_files)}  Common locs: {len(common_locs)}")

    def corr_matrix(path, y0, y1):
        df = safe_read_csv(path)
        if df is None: return None
        df["date"] = iso_week_to_datetime(df["year"], df["week"])
        df = df[(df["date"].dt.year >= y0) & (df["date"].dt.year <= y1)]
        X = df[common_locs].apply(pd.to_numeric, errors="coerce")
        corr = X.corr(method="pearson", min_periods=10)
        valid = ~corr.isna().all(axis=0)
        corr_clean = corr.loc[valid, valid]
        prefix = corr_clean.index.to_series().str[:3]
        keep = corr_clean.index[~prefix.duplicated()]
        return X[keep].corr(method="pearson", min_periods=10).to_numpy(dtype=float)

    def group_mean(files, y0, y1):
        mats = [m for m in (corr_matrix(p, y0, y1) for p in files) if m is not None]
        return np.nanmean(np.stack(mats, axis=0), axis=0)

    gcm_means = [group_mean(gcm_files, y0, y1) for _, y0, y1 in PERIODS]
    knn_means = [group_mean(knn_files, y0, y1) for _, y0, y1 in PERIODS]

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    vmin, vmax = 0.9, 1.0
    for c, (label, _, _) in enumerate(PERIODS):
        for r, (mats, row_label) in enumerate([(gcm_means, "GCMs (all 36)"),
                                                 (knn_means, f"KNN transient (scen01-{N_KNN_SCENARIOS_FOR_PLOTS:02d})")]):
            ax = axes[r, c]
            im = ax.imshow(mats[c], vmin=vmin, vmax=vmax, aspect="auto")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_xlabel("Location index"); ax.set_ylabel("Location index")
            ax.set_title(f"{label}\n{row_label}" if r == 0 else row_label)

    fig.subplots_adjust(left=0.12)
    cax = fig.add_axes([0.04, 0.15, 0.02, 0.7])
    fig.colorbar(im, cax=cax).set_label("Mean Pearson r")
    fig.suptitle(title, y=0.98)
    fig.tight_layout()
    out = PLOT_DIR / out_name
    fig.savefig(out, dpi=200); plt.close(fig)
    print(f"Saved: {out}")


def fig1_temp_heatmaps():
    print("\n=== Figure 1: Temperature spatial-correlation heatmaps ===")
    _spatial_corr_heatmaps("temp", "Mean cross-site temperature correlation (Tprom)",
                           "mean_spatial_corr_6panel_Tprom.png")


def fig2_precip_heatmaps():
    print("\n=== Figure 2: Precipitation spatial-correlation heatmaps ===")
    _spatial_corr_heatmaps("precip", "Mean cross-site precipitation correlation (PP)",
                           "mean_spatial_corr_6panel_PP.png")

# ============================================================
# Figure 3 -- monthly T-P spatial correlation boxplots
# ============================================================

def fig3_monthly_tp_boxplots():
    """NOTE: this is a SPATIAL cross-variable diagnostic -- for each week it
    correlates temperature-across-sites against precip-across-sites. It does
    NOT test temporal T-P coupling (whether hot years/weeks trend dry over
    the century). Since this run applies no shuffle/conditioning, this mostly
    reflects whatever spatial T-P structure the KNN historical pool already had."""
    print("\n=== Figure 3: Monthly T-P spatial correlation boxplots ===")
    MIN_LOCATIONS_FOR_CORR = 3

    gcm_temp_files   = list_gcm_files("temp")
    gcm_precip_files = list_gcm_files("precip")
    knn_temp_files   = list_knn_files("temp")
    knn_precip_files = list_knn_files("precip")

    def gcm_key(p):
        m = GCM_TEMP_RE.match(p.name) or GCM_PRECIP_RE.match(p.name)
        return f"{m.group(1)}_{m.group(2)}" if m else p.stem

    def knn_key(p):
        m = KNN_TEMP_RE.match(p.name) or KNN_PRECIP_RE.match(p.name)
        return f"{m.group(1)}_{m.group(2)}_scen{m.group(3)}" if m else p.stem

    gcm_temp_dict = {gcm_key(p): p for p in gcm_temp_files}
    gcm_prec_dict = {gcm_key(p): p for p in gcm_precip_files}
    knn_temp_dict = {knn_key(p): p for p in knn_temp_files}
    knn_prec_dict = {knn_key(p): p for p in knn_precip_files}

    gcm_pairs = [(gcm_temp_dict[k], gcm_prec_dict[k]) for k in sorted(gcm_temp_dict) if k in gcm_prec_dict]
    knn_pairs = [(knn_temp_dict[k], knn_prec_dict[k]) for k in sorted(knn_temp_dict) if k in knn_prec_dict]
    print(f"GCM pairs: {len(gcm_pairs)}  KNN pairs: {len(knn_pairs)}")

    common_locs = common_locations([gcm_temp_files + knn_temp_files, gcm_precip_files + knn_precip_files])

    def weekly_tp_corr(tp_path, pp_path):
        df_t = load_weekly_climate_csv(tp_path)
        df_p = load_weekly_climate_csv(pp_path)
        idx = df_t.index.intersection(df_p.index)
        df_t = df_t.loc[idx, [c for c in common_locs if c in df_t.columns]]
        df_p = df_p.loc[idx, [c for c in common_locs if c in df_p.columns]]
        shared = [c for c in df_t.columns if c in df_p.columns]
        r_vals = []
        for d in idx:
            a = df_t.loc[d, shared].to_numpy(dtype=float)
            b = df_p.loc[d, shared].to_numpy(dtype=float)
            ok = np.isfinite(a) & np.isfinite(b)
            r_vals.append(np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() >= MIN_LOCATIONS_FOR_CORR else np.nan)
        return pd.Series(r_vals, index=idx)

    def monthly_pooled(pairs, y0, y1):
        monthly = [[] for _ in range(12)]
        for tp, pp in pairs:
            rts = weekly_tp_corr(tp, pp)
            sel = rts[(rts.index.year >= y0) & (rts.index.year <= y1)].dropna()
            for m in range(1, 13):
                v = sel[sel.index.month == m].to_numpy()
                if v.size:
                    monthly[m - 1].append(v)
        return [np.concatenate(v) if v else np.array([]) for v in monthly]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    months = np.arange(1, 13)
    month_labels = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    offsets = [-0.18, +0.18]; width = 0.28

    for ax, (label, y0, y1) in zip(axes, PERIODS):
        g1_vals = monthly_pooled(gcm_pairs, y0, y1)
        g2_vals = monthly_pooled(knn_pairs, y0, y1)
        data, pos, colors = [], [], []
        for i, m in enumerate(months):
            data.append(g1_vals[i]); pos.append(m + offsets[0]); colors.append("chocolate")
            data.append(g2_vals[i]); pos.append(m + offsets[1]); colors.append("steelblue")
        bp = ax.boxplot(data, positions=pos, widths=width, showfliers=False, patch_artist=True)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color); patch.set_alpha(0.75); patch.set_edgecolor("black")
        for med in bp["medians"]:
            med.set_color("black"); med.set_linewidth(1.2)
        ax.set_xticks(months); ax.set_xticklabels(month_labels)
        ax.set_title(label); ax.set_xlabel("Month"); ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("Weekly spatial corr: corr(T_locations, P_locations)")
    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor="chocolate", edgecolor="black", alpha=0.75),
        plt.Rectangle((0, 0), 1, 1, facecolor="steelblue", edgecolor="black", alpha=0.75),
    ]
    fig.legend(legend_handles, ["GCMs (all 36)", f"KNN transient (scen01-{N_KNN_SCENARIOS_FOR_PLOTS:02d})"],
               loc="upper center", ncol=2, frameon=False)
    fig.suptitle("Monthly distribution of weekly T-PP spatial correlation\n(GCMs vs KNN transient, plain delta-forcing)", y=1.05)
    plt.tight_layout()
    out = PLOT_DIR / "monthly_tp_corr_boxplots.png"
    fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"Saved: {out}")

# ============================================================
# Figure 4 -- difference heatmaps (GCMs minus KNN)
# ============================================================

def fig4_diff_heatmaps():
    print("\n=== Figure 4: Difference heatmaps (GCMs minus KNN transient) ===")
    gcm_files = list_gcm_files("temp")
    knn_files = list_knn_files("temp")
    common_locs = common_locations([gcm_files, knn_files])
    print(f"GCM: {len(gcm_files)}  KNN: {len(knn_files)}  Common locs: {len(common_locs)}")

    def _kept_labels(path, y0, y1):
        df = pd.read_csv(path)
        df["date"] = iso_week_to_datetime(df["year"], df["week"])
        df = df[(df["date"].dt.year >= y0) & (df["date"].dt.year <= y1)]
        X = df[common_locs].apply(pd.to_numeric, errors="coerce")
        corr = X.corr(method="pearson", min_periods=10)
        valid = ~corr.isna().all(axis=0)
        corr_clean = corr.loc[valid, valid]
        prefix = corr_clean.index.to_series().str[:3]
        return corr_clean.index[~prefix.duplicated()].tolist()

    def corr_matrix(path, y0, y1, kept):
        df = pd.read_csv(path)
        df["date"] = iso_week_to_datetime(df["year"], df["week"])
        df = df[(df["date"].dt.year >= y0) & (df["date"].dt.year <= y1)]
        X = df[[c for c in kept if c in df.columns]].apply(pd.to_numeric, errors="coerce")
        return X.corr(method="pearson", min_periods=10).to_numpy(dtype=float)

    def group_mean(files, y0, y1, kept):
        mats = [corr_matrix(p, y0, y1, kept) for p in files]
        return np.nanmean(np.stack(mats, axis=0), axis=0)

    kept = _kept_labels(gcm_files[0], PERIODS[0][1], PERIODS[0][2])
    diff_mats = []
    for label, y0, y1 in PERIODS:
        diff_mats.append(group_mean(gcm_files, y0, y1, kept) - group_mean(knn_files, y0, y1, kept))
        print(f"Computed diff for {label}")

    all_vals = np.concatenate([m[np.isfinite(m)].ravel() for m in diff_mats])
    vmax = max(float(np.quantile(np.abs(all_vals), 0.99)) if all_vals.size else 1.0, 1e-6)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True)
    for ax, (label, _, _), mat in zip(axes, PERIODS, diff_mats):
        im = ax.imshow(mat, vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_title(f"{label}\n(GCMs - KNN transient)")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel("Location index"); ax.set_ylabel("Location index")

    fig.subplots_adjust(left=0.14, right=0.98, wspace=0.25)
    cax = fig.add_axes([0.06, 0.18, 0.02, 0.64])
    fig.colorbar(im, cax=cax).set_label("Delta Mean Pearson r  (GCMs - KNN transient)")
    fig.suptitle("Difference in mean cross-site temperature correlation", y=1.02)
    out = PLOT_DIR / "diff_spatial_corr_3panel_Tprom.png"
    fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"Saved: {out}")

# ============================================================
# Figure 5 -- distance-decay correlation KDE
# ============================================================

def fig5_distance_decay_kde(var_flag=1):
    """Requires geopandas, seaborn, scipy + data/shp/WEAPNode.shp. var_flag: 0=temp, 1=precip."""
    import geopandas as gpd
    import seaborn as sns
    from scipy.spatial.distance import pdist, squareform

    VAR_NAME = {0: "Temperature", 1: "Precipitation"}
    print(f"\n=== Figure 5: Distance-decay correlation KDE ({VAR_NAME[var_flag]}) ===")
    X_MAX_KM = 125
    Y_MIN, Y_MAX = (0.85, 1.0) if var_flag == 0 else (0.5, 1.0)
    MIN_PAIRS = 30
    MONTH_ABBR = {1:"JAN",2:"FEB",3:"MAR",4:"APR",5:"MAY",6:"JUN",7:"JUL",8:"AUG",9:"SEP",10:"OCT",11:"NOV",12:"DEC"}

    sites = gpd.read_file(NODES_SHP)
    if not all(sites.geometry.geom_type == "Point"):
        sites = sites.copy(); sites["geometry"] = sites.geometry.centroid
    sites = sites[[SITE_ID_FIELD, "geometry"]].rename(columns={SITE_ID_FIELD: "site_id"}).dropna()
    sites["site_id"] = sites["site_id"].astype(str)
    site_ids = sites["site_id"].to_numpy()
    n_sites = len(site_ids)
    site_to_idx = {sid: i for i, sid in enumerate(site_ids)}
    coords = np.column_stack([sites.geometry.x.to_numpy(), sites.geometry.y.to_numpy()])
    dist_full_km = squareform(pdist(coords)) / 1000.0

    var_key = "temp" if var_flag == 0 else "precip"
    all_files = list_gcm_files(var_key) + list_knn_files(var_key)
    print(f"Total files: {len(all_files)}")

    def pair_records(df):
        common = [c for c in df.columns if c in site_to_idx]
        if len(common) < 2: return pd.DataFrame()
        idx = np.array(sorted(site_to_idx[s] for s in common), dtype=int)
        cols = [site_ids[i] for i in idx]
        X = df[cols].to_numpy(dtype=float)
        month_arr = df.index.month.to_numpy()
        dist_sub = dist_full_km[np.ix_(idx, idx)]
        tri = np.triu_indices(len(idx), k=1)
        pair_id = idx[tri[0]] * n_sites + idx[tri[1]]
        dist_upper = dist_sub[tri]
        out = []
        for m in range(1, 13):
            Xm = X[month_arr == m]
            if Xm.shape[0] < MIN_PAIRS: continue
            C = np.corrcoef(Xm, rowvar=False)
            corr = C[tri]
            mask = ~np.isnan(corr)
            out.append(pd.DataFrame({"month": m, "pair_id": pair_id[mask], "distance_km": dist_upper[mask], "corr": corr[mask]}))
        return pd.concat(out) if out else pd.DataFrame()

    all_records = []
    for path in all_files:
        df = load_weekly_climate_csv(path)
        rec = pair_records(df)
        if not rec.empty:
            all_records.append(rec)

    all_df = pd.concat(all_records, ignore_index=True)
    avg_df = (all_df.groupby(["month", "pair_id"], as_index=False)
              .agg(distance_km=("distance_km", "first"), corr_mean=("corr", "mean")))
    avg_df["month_name"] = avg_df["month"].map(MONTH_ABBR)

    g = sns.FacetGrid(avg_df, col="month_name", col_wrap=4, height=3.2, aspect=1.1, sharex=True, sharey=True)
    filled_handles = []

    def panel(data, **kwargs):
        filled = sns.kdeplot(data=data, x="distance_km", y="corr_mean", fill=True, cmap="YlOrRd", thresh=0.02, levels=60)
        filled_handles.append(filled)
        sns.kdeplot(data=data, x="distance_km", y="corr_mean", fill=False, levels=6, linewidths=0.7, color="black", alpha=0.6)

    g.map_dataframe(panel)
    for ax in g.axes.flatten():
        ax.set_title(ax.get_title().split(" = ")[-1]); ax.grid(True, alpha=0.6)
    g.set_axis_labels("Distance [km]", "Mean correlation")
    g.set(xlim=(0, X_MAX_KM), ylim=(Y_MIN, Y_MAX))
    g.fig.subplots_adjust(right=0.88, top=0.92)
    if filled_handles and filled_handles[0].collections:
        cax = g.fig.add_axes([0.90, 0.20, 0.02, 0.60])
        g.fig.colorbar(filled_handles[0].collections[0], cax=cax).set_label("Relative density")

    g.fig.suptitle(f"Mean correlation vs. distance -- {VAR_NAME[var_flag]} (GCMs + KNN transient)", fontsize=14)
    plt.tight_layout(rect=[0, 0, 0.88, 0.95])
    out = PLOT_DIR / f"seasonal_kde_all_{var_key}.png"
    g.fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(g.fig)
    print(f"Saved: {out}")

# ============================================================
# RUN
# ============================================================

FIGURES = {
    1: fig1_temp_heatmaps,
    2: fig2_precip_heatmaps,
    3: fig3_monthly_tp_boxplots,
    4: fig4_diff_heatmaps,
    5: lambda: (fig5_distance_decay_kde(var_flag=0), fig5_distance_decay_kde(var_flag=1)),
}
DEFAULT_FIGURES = [1, 2, 3, 4]


def main():
    parser = argparse.ArgumentParser(description="Make the manuscript figures.")
    parser.add_argument("--figures", type=int, nargs="+", choices=sorted(FIGURES),
                        help="Figure numbers to make (default: 1 2 3 4).")
    parser.add_argument("--all", action="store_true", help="Make all figures, including the distance-decay KDE.")
    args = parser.parse_args()

    selected = sorted(FIGURES) if args.all else (args.figures or DEFAULT_FIGURES)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    for n in selected:
        FIGURES[n]()
    print("\nDone.")


if __name__ == "__main__":
    main()
