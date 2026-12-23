"""
Manuscript figures (TRAMMGEN)
======================================================================================
Recreates manuscript figures that compare the generated scenarios with the
historical observations, the downscaled GCMs and the WEAP streamflow simulations:

  Figure 3  fig3_trajectories.png          20-year moving average of basin temperature (a),
                                           precipitation (b) and total WEAP streamflow (c)
  Figure 4  fig4_monthly_mean.png          weekly basin precipitation and temperature by month
  Figure 5  fig5_monthly_std.png           within-month standard deviation of weekly basin
                                           precipitation and temperature
  Figure 6  fig6_autocorrelation.png       weekly-anomaly autocorrelation, lags 1-10 weeks
  Figure 7  fig7_spatial_correlation.png   site-pair correlation vs distance (needs data/shp/)
  Figure 8  fig8_tp_correlation.png        weekly cross-site temperature-precipitation correlation
  Figure 9  fig9_streamflow.png            weekly WEAP streamflow at Rio Maipo at Las Hualtatas

Inputs: data/hist/, data/gcm/, data/shp/, outputs/stationary/ and outputs/transient/
(written by knn_transient.py), and the WEAP results in outputs/WEAP_gcm/,
outputs/WEAP_transient/ and outputs/WEAP_stationary/. Figures are saved to plots/.
Figure 3c and Figure 9 are left out if outputs/WEAP_*/ is empty.

Usage (after running codes/knn_transient.py):
  - All figures:   python codes/make_plots.py
  - One figure:    in Spyder or VS Code, run the Setup, Helpers and Load data sections
                   once, then run any Figure section.
"""

#%% Setup: imports, settings and plot style
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent) if "__file__" in globals() else "codes")
from config import (
    REFERENCE_TEMP_FILE, REFERENCE_PRECIP_FILE, GCM_DIR, STATIONARY_DIR, TRANSIENT_DIR, PLOT_DIR,
    NODES_SHP, SITE_ID_FIELD, WEAP_DIRS, FLOW_NODE, TOTAL_FLOW_NODES, WEAP_REF_PERIOD,
    MODELS, EXPERIMENTS, N_REPLICATES_PER_COMBO, N_STATIONARY_TOTAL,
    REF_PERIOD, BASELINE_START, BASELINE_END, STATIONARY_PERIOD, NEAR_TERM, END_OF_CENTURY,
    ROLLING_YEARS, MAX_LAG,
)

# Constant series (zero variance) give NaN correlations; these are skipped with nanmean.
warnings.filterwarnings("ignore", category=RuntimeWarning)

COLORS = {"ref": "#E3B25B", "stat": "#6E9F80", "gcm": "#C35B6E", "trans": "#8399CB"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
NEAR_LABEL = f"Near-term ({NEAR_TERM[0]}\u2013{NEAR_TERM[1]})"
END_LABEL = f"End-of-century ({END_OF_CENTURY[0]}\u2013{END_OF_CENTURY[1]})"

PLOT_DIR.mkdir(parents=True, exist_ok=True)


#%% Helpers: scenario files and statistics

def gcm_pairs():
    return [(GCM_DIR / f"Tprom_semanal_{m}_{s}.csv", GCM_DIR / f"PP_semanal_{m}_{s}.csv")
            for m in MODELS for s in EXPERIMENTS]


def transient_pairs():
    return [(TRANSIENT_DIR / f"temp_transient_{m}_{s}_scen{r:02d}_1979_2099.csv",
             TRANSIENT_DIR / f"precip_transient_{m}_{s}_scen{r:02d}_1979_2099.csv")
            for m in MODELS for s in EXPERIMENTS for r in range(1, N_REPLICATES_PER_COMBO + 1)]


def stationary_pairs():
    return [(STATIONARY_DIR / f"temp_stationary_scen{g:03d}_1979_2099.csv",
             STATIONARY_DIR / f"precip_stationary_scen{g:03d}_1979_2099.csv")
            for g in range(1, N_STATIONARY_TOTAL + 1)]


def week_to_month(years, weeks):
    """Calendar month of each week, taken at its middle day (day 7*(w-1)+4 of the year)."""
    mid = (pd.to_datetime(np.asarray(years).astype(str), format="%Y")
           + pd.to_timedelta((np.asarray(weeks) - 1) * 7 + 3, unit="D"))
    return mid.month.to_numpy()


def mean_acf(x, weeks, max_lag):
    """Autocorrelation of standardized weekly anomalies (departure from each site's
    weekly mean, divided by its weekly standard deviation), lags 1..max_lag,
    averaged across sites."""
    anom = np.full(x.shape, np.nan)
    for w in np.unique(weeks):
        m = weeks == w
        sd = x[m].std(axis=0)
        anom[m] = (x[m] - x[m].mean(axis=0)) / np.where(sd > 0, sd, np.nan)
    acf = []
    for k in range(1, max_lag + 1):
        a = anom[:-k] - anom[:-k].mean(axis=0)
        b = anom[k:] - anom[k:].mean(axis=0)
        r = (a * b).sum(axis=0) / np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0))
        acf.append(np.nanmean(r))
    return np.array(acf)


def rowwise_corr(a, b):
    """Pearson correlation between rows of a and b (one value per week, across sites)."""
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))


class Group:
    """Statistics of one group of series (reference, stationary, GCMs or transient)
    for the periods the figures need."""

    def __init__(self, periods, corr_periods=()):
        self.periods = periods                # {name: (y0, y1)}
        self.corr_periods = corr_periods      # periods that need site-pair correlations (Figure 7)
        self.annual_T, self.annual_P, self.annual_years = [], [], None
        self.weekly = {p: [] for p in periods}
        self.monthly_std = {p: [] for p in periods}
        self.acf_T = {p: [] for p in periods}
        self.acf_P = {p: [] for p in periods}
        self.tp = {p: [] for p in periods}
        self.corr_sum, self.corr_n = {}, {}
        self.sites = None

    def add(self, t_path, p_path):
        t = pd.read_csv(t_path)
        p = pd.read_csv(p_path)
        years, weeks = t["year"].to_numpy(), t["week"].to_numpy()
        T, P = t.iloc[:, 2:].to_numpy(float), p.iloc[:, 2:].to_numpy(float)
        self.sites = t.columns[2:].tolist()
        months = week_to_month(years, weeks)

        # Figure 3: annual basin means over the whole record
        annual = pd.DataFrame({"year": years, "T": T.mean(axis=1), "P": P.mean(axis=1)}).groupby("year").mean()
        self.annual_years = annual.index.to_numpy()
        self.annual_T.append(annual["T"].to_numpy())
        self.annual_P.append(annual["P"].to_numpy())

        for name, (y0, y1) in self.periods.items():
            m = (years >= y0) & (years <= y1)
            Tm, Pm, wk = T[m], P[m], weeks[m]

            # Figure 4: weekly basin-average values, grouped by calendar month
            df = pd.DataFrame({"year": years[m], "month": months[m], "T": Tm.mean(axis=1), "P": Pm.mean(axis=1)})
            self.weekly[name].append(df[["month", "T", "P"]])
            # Figure 5: standard deviation of the weekly basin values within each year and month
            self.monthly_std[name].append(df.groupby(["year", "month"])[["T", "P"]].std(ddof=0).reset_index())

            # Figure 6: weekly-anomaly autocorrelation
            self.acf_T[name].append(mean_acf(Tm, wk, MAX_LAG))
            self.acf_P[name].append(mean_acf(Pm, wk, MAX_LAG))

            # Figure 8: weekly temperature-precipitation correlation across sites
            self.tp[name].append(pd.DataFrame({"month": months[m], "r": rowwise_corr(Tm, Pm)}))

            # Figure 7: site-pair correlations, averaged over the series in this group
            if name in self.corr_periods:
                for var, X in (("T", Tm), ("P", Pm)):
                    C = np.corrcoef(X, rowvar=False)
                    key = (name, var)
                    if key not in self.corr_sum:
                        self.corr_sum[key] = np.zeros_like(C)
                        self.corr_n[key] = np.zeros_like(C)
                    ok = np.isfinite(C)
                    self.corr_sum[key][ok] += C[ok]
                    self.corr_n[key][ok] += 1

    def weekly_df(self, name):
        return pd.concat(self.weekly[name], ignore_index=True)

    def monthly_std_df(self, name):
        return pd.concat(self.monthly_std[name], ignore_index=True)

    def tp_df(self, name):
        return pd.concat(self.tp[name], ignore_index=True)

    def mean_corr(self, name, var):
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.corr_sum[(name, var)] / self.corr_n[(name, var)]


def collect(label, pairs, periods, corr_periods=()):
    group = Group(periods, corr_periods)
    for i, (t_path, p_path) in enumerate(pairs, 1):
        if not t_path.exists() or not p_path.exists():
            raise FileNotFoundError(f"Missing {t_path.name} or {p_path.name}. "
                                    f"Run codes/knn_transient.py first and check data/.")
        group.add(t_path, p_path)
        if i % 12 == 0 or i == len(pairs):
            print(f"  {label}: {i}/{len(pairs)} read")
    return group


#%% Helpers: WEAP streamflow

M3S_TO_MCM_PER_WEEK = 7 * 24 * 3600 / 1e6     # 1 m3/s sustained for a week = 0.6048 million m3


def read_weap(path):
    """Read a WEAP export (three title lines, then 'Scenario' + one column per run;
    rows labelled 'Wk <week> <year>'). Returns years, weeks and flows in m3/s."""
    with open(path) as f:
        unit = [next(f) for _ in range(3)][2].strip().lower()
    d = pd.read_csv(path, skiprows=3)
    t = d.iloc[:, 0].str.extract(r"Wk\s*(\d+)\s+(\d+)").astype(int)
    flows = d.iloc[:, 1:].astype(float)
    if unit.startswith("million cubic meter"):
        flows = flows / M3S_TO_MCM_PER_WEEK
    elif not unit.startswith("cubic meters per second"):
        raise ValueError(f"Unexpected unit '{unit}' in {path}")
    return t[1].to_numpy(), t[0].to_numpy(), flows


def load_weap():
    """Flow at FLOW_NODE (m3/s) and total flow over TOTAL_FLOW_NODES (MCM/week) for each
    run set present in outputs/WEAP_*/. Returns {} if there are no WEAP results."""
    out = {}
    for group, folder in WEAP_DIRS.items():
        if not (folder / f"{FLOW_NODE}.csv").exists():
            continue
        years, weeks, flow = read_weap(folder / f"{FLOW_NODE}.csv")
        entry = {"years": years, "weeks": weeks, "flow": flow.to_numpy()}
        if all((folder / f"{n}.csv").exists() for n in TOTAL_FLOW_NODES):
            parts = [read_weap(folder / f"{n}.csv")[2] for n in TOTAL_FLOW_NODES]
            for p in parts[1:]:
                if list(p.columns) != list(parts[0].columns):
                    raise ValueError(f"Run columns differ between WEAP node files in {folder}")
            entry["total"] = sum(p.to_numpy() for p in parts) * M3S_TO_MCM_PER_WEEK
        out[group] = entry
    return out


def weap_monthly(entry, period):
    """Weekly flows in a period as a DataFrame with 'month' and 'Q' for the boxplots."""
    m = (entry["years"] >= period[0]) & (entry["years"] <= period[1])
    months = week_to_month(entry["years"][m], entry["weeks"][m])
    q = entry["flow"][m]
    return pd.DataFrame({"month": np.repeat(months, q.shape[1]), "Q": q.ravel()})


#%% Helpers: plotting

def panel_letter(ax, letter):
    ax.text(-0.06, 1.04, letter, transform=ax.transAxes, fontsize=13, fontweight="bold", va="bottom")


def grouped_boxplot(ax, series, whis=1.5):
    """series: list of (label, color, DataFrame with 'month' and the value column, value column).
    whis: matplotlib whisker rule (1.5 = 1.5 x IQR; (0, 100) = minimum to maximum)."""
    n = len(series)
    width = 0.8 / n
    handles = []
    for i, (label, color, df, col) in enumerate(series):
        data = [df.loc[df["month"] == m, col].dropna().to_numpy() for m in range(1, 13)]
        pos = np.arange(1, 13) + (i - (n - 1) / 2) * width
        bp = ax.boxplot(data, positions=pos, widths=width * 0.85, showfliers=False,
                        patch_artist=True, manage_ticks=False, whis=whis)
        for box in bp["boxes"]:
            box.set(facecolor=color, edgecolor="black", linewidth=0.8)
        for med in bp["medians"]:
            med.set(color="black", linewidth=1.2)
        handles.append(Patch(facecolor=color, edgecolor="black", label=label))
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(MONTHS)
    ax.set_xlim(0.4, 12.6)
    ax.grid(axis="y", alpha=0.3)
    return handles


def rolling_mean(years, values):
    """ROLLING_YEARS-year trailing mean of the annual means, over the generated period."""
    roll = pd.Series(values).groupby(years).mean().rolling(ROLLING_YEARS, min_periods=ROLLING_YEARS).mean()
    return roll.loc[STATIONARY_PERIOD[0]:STATIONARY_PERIOD[1]]


def monthly_boxplot_figure(stat):
    """Layout shared by Figure 4 (stat='mean') and Figure 5 (stat='std')."""
    get = (lambda g, p: G[g].weekly_df(p)) if stat == "mean" else (lambda g, p: G[g].monthly_std_df(p))
    ref, st = get("ref", "ref"), get("stat", "stat")
    gn, ge = get("gcm", "near"), get("gcm", "end")
    tn, te = get("trans", "near"), get("trans", "end")

    fig = plt.figure(figsize=(12, 13), constrained_layout=True)
    gs = fig.add_gridspec(3, 2)
    ax = {k: fig.add_subplot(gs[i, j]) for k, (i, j) in
          zip("abcdef", [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)])}

    for k, var, unit in [("a", "P", "mm/wk"), ("b", "T", "\u00b0C")]:
        h = grouped_boxplot(ax[k], [("Reference (historical)", COLORS["ref"], ref, var),
                                    ("Stationary k-NN", COLORS["stat"], st, var)])
        ax[k].set_ylabel(f"{'Precipitation' if var == 'P' else 'Temperature'} {stat} ({unit})")
        ax[k].set_xlabel("Month")
        if k == "a":
            ax[k].legend(handles=h, loc="upper left", fontsize=8)

    for (kn, ke), var, unit in [(("c", "d"), "P", "mm/wk"), (("e", "f"), "T", "\u00b0C")]:
        h = grouped_boxplot(ax[kn], [("Reference (historical)", COLORS["ref"], ref, var),
                                     ("GCM (downscaled)", COLORS["gcm"], gn, var),
                                     ("Transient", COLORS["trans"], tn, var)])
        grouped_boxplot(ax[ke], [("GCM (downscaled)", COLORS["gcm"], ge, var),
                                 ("Transient", COLORS["trans"], te, var)])
        ax[ke].sharey(ax[kn])
        ax[kn].set_title(NEAR_LABEL)
        ax[ke].set_title(END_LABEL)
        ax[kn].set_ylabel(f"{'Precipitation' if var == 'P' else 'Temperature'} {stat} ({unit})")
        if kn == "c":
            ax[kn].legend(handles=h, loc="upper left", fontsize=8)

    for k in "ef":
        ax[k].set_xlabel("Month")
    for k, a in ax.items():
        panel_letter(a, k)
    return fig, ax


def save(fig, name):
    fig.savefig(PLOT_DIR / name, dpi=300)
    print(f"Saved: {PLOT_DIR / name}")


#%% Load data (run once before any Figure section; takes a few minutes)
print("Reading data ...")
G = {
    "ref":   collect("reference",  [(REFERENCE_TEMP_FILE, REFERENCE_PRECIP_FILE)], {"ref": REF_PERIOD}),
    "stat":  collect("stationary", stationary_pairs(), {"stat": STATIONARY_PERIOD}),
    "gcm":   collect("GCMs",       gcm_pairs(),        {"near": NEAR_TERM, "end": END_OF_CENTURY}, ("near", "end")),
    "trans": collect("transient",  transient_pairs(),  {"near": NEAR_TERM, "end": END_OF_CENTURY}, ("near", "end")),
}
W = load_weap()
print(f"WEAP run sets found: {sorted(W) or 'none'}")


#%% Figure 3: 20-year moving average of basin temperature, precipitation and total streamflow
has_flow = all(k in W and "total" in W[k] for k in ("gcm", "transient"))
if not has_flow:
    print("Figure 3: no WEAP results in outputs/WEAP_*/, so panel c (streamflow) is left out")
n_panels = 3 if has_flow else 2
fig, axes = plt.subplots(n_panels, 1, figsize=(7.5, 4 * n_panels), sharex=True, constrained_layout=True)
styles = {"gen": ("gray", "Generated scenarios", 0.35, 1), "gcm": ("#E8A33D", "GCM projections", 0.8, 2)}

for ax, var, ylabel in [(axes[0], "T", "Temperature (\u00b0C)"), (axes[1], "P", "Precipitation (mm/wk)")]:
    for key, style in [("trans", styles["gen"]), ("gcm", styles["gcm"])]:
        color, label, alpha, z = style
        g = G[key]
        for k, vals in enumerate(getattr(g, f"annual_{var}")):
            roll = rolling_mean(g.annual_years, vals)
            ax.plot(roll.index, roll.values, color=color, alpha=alpha, lw=0.9, zorder=z,
                    label=label if k == 0 else None)
    ax.set_ylabel(ylabel)

# Same precipitation axis as the manuscript (lines above 16.5 mm/wk run off the top)
axes[1].set_ylim(6, 16.5)
axes[1].set_yticks(range(6, 17, 2))

if has_flow:
    for key, style in [("transient", styles["gen"]), ("gcm", styles["gcm"])]:
        color, label, alpha, z = style
        e = W[key]
        for k in range(e["total"].shape[1]):
            roll = rolling_mean(e["years"], e["total"][:, k])
            axes[2].plot(roll.index, roll.values, color=color, alpha=alpha, lw=0.9, zorder=z)
    axes[2].set_ylabel("Total streamflow (MCM/wk)")

for ax, letter in zip(axes, "abc"):
    ax.spines[["top", "right"]].set_visible(False)
    panel_letter(ax, letter)
axes[0].legend(frameon=False, loc="upper left")
axes[-1].set_xlabel("Year")
axes[-1].set_xlim(STATIONARY_PERIOD[0], STATIONARY_PERIOD[1])
save(fig, "fig3_trajectories.png")


#%% Figure 4: weekly basin precipitation and temperature by month (generated vs historical and GCMs)
fig, ax = monthly_boxplot_figure("mean")
# Precipitation axes start at 0, as in the manuscript (the rescaled stationary series
# contain a few small negative values)
for k in "acd":
    ax[k].set_ylim(bottom=0)
save(fig, "fig4_monthly_mean.png")


#%% Figure 5: within-month standard deviation of weekly basin precipitation and temperature
fig, ax = monthly_boxplot_figure("std")
save(fig, "fig5_monthly_std.png")


#%% Figure 6: weekly-anomaly autocorrelation, lags 1-10 weeks
lags = np.arange(1, MAX_LAG + 1)
near = f"{NEAR_TERM[0]}\u2013{NEAR_TERM[1]}"


def acf_band(group, period, var):
    a = np.array(getattr(G[group], f"acf_{var}")[period])
    return np.median(a, axis=0), np.percentile(a, 5, axis=0), np.percentile(a, 95, axis=0)


fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
for ax, var, title, letter in [(axes[0], "T", "Temperature", "a"), (axes[1], "P", "Precipitation", "b")]:
    med, lo, hi = acf_band("gcm", "near", var)
    ax.fill_between(lags, lo, hi, color="0.85", alpha=0.6, lw=0, label=f"GCMs, {near} (5\u201395%, ref. only)")
    ax.plot(lags, med, ":", color="0.3", lw=1.4, label=f"GCMs, {near} (median, ref. only)")
    med, lo, hi = acf_band("stat", "stat", var)
    ax.fill_between(lags, lo, hi, color="#AFC3E3", alpha=0.5, lw=0, label="Stationary KNN (5\u201395%)")
    ax.plot(lags, med, color="#4C72B0", lw=1.6, label="Stationary KNN (median)")
    med, lo, hi = acf_band("trans", "near", var)
    ax.fill_between(lags, lo, hi, color="#B9DDB9", alpha=0.45, lw=0, label=f"Transient KNN, {near} (5\u201395%)")
    ax.plot(lags, med, "--", color="#3B8A3B", lw=1.6, label=f"Transient KNN, {near} (median)")
    hist = getattr(G["ref"], f"acf_{var}")["ref"][0]
    ax.plot(lags, hist, color="black", lw=2, label=f"Historical ({BASELINE_START}\u2013{BASELINE_END})")
    ax.axhline(0, color="0.5", lw=0.6)
    ax.set_xticks(lags)
    ax.set_xlabel("Lag (weeks)")
    ax.set_ylabel("Autocorrelation")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    panel_letter(ax, letter)

handles, labels = axes[0].get_legend_handles_labels()
order = [6, 3, 2, 5, 4, 1, 0]
fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="outside upper center",
           ncol=4, frameon=False, fontsize=8)
save(fig, "fig6_autocorrelation.png")


#%% Figure 7: site-pair correlation vs distance (2-D density), GCMs vs generated
if not NODES_SHP.exists():
    print(f"Figure 7: {NODES_SHP} not found; skipped")
else:
    import geopandas as gpd
    from scipy.spatial.distance import pdist, squareform
    from scipy.stats import gaussian_kde

    sites = G["trans"].sites
    nodes = gpd.read_file(NODES_SHP)
    nodes = nodes[nodes.geom_type == "Point"]
    xy = {str(n): (g.x, g.y) for n, g in zip(nodes[SITE_ID_FIELD], nodes.geometry)}
    idx = np.array([i for i, s in enumerate(sites) if s in xy])
    print(f"Figure 7: {len(idx)} of {len(sites)} sites have coordinates in {NODES_SHP.name}")
    dist_km = squareform(pdist(np.array([xy[sites[i]] for i in idx]))) / 1000.0   # coordinates in metres
    iu = np.triu_indices(len(idx), k=1)
    d = dist_km[iu]

    XX, YY = np.meshgrid(np.linspace(0, 125, 126), np.linspace(0.7, 1.0, 121))
    rows = [("trans", "T", "Generated\nTemperature"), ("gcm", "T", "GCM\nTemperature"),
            ("trans", "P", "Generated\nPrecipitation"), ("gcm", "P", "GCM\nPrecipitation")]

    # Density for every panel first, so all panels share one colour scale
    dens = {}
    for group, var, _ in rows:
        for period in ("near", "end"):
            C = G[group].mean_corr(period, var)[np.ix_(idx, idx)][iu]
            ok = np.isfinite(C)
            kde = gaussian_kde(np.vstack([d[ok], C[ok]]))
            dens[(group, var, period)] = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
    top = max(v.max() for v in dens.values())

    fig, axes = plt.subplots(4, 2, figsize=(9, 11), sharex=True, sharey=True, constrained_layout=True)
    letters = iter("abcdefgh")
    for r, (group, var, row_label) in enumerate(rows):
        for c, (period, title) in enumerate([("near", NEAR_LABEL), ("end", END_LABEL)]):
            ax = axes[r, c]
            cf = ax.contourf(XX, YY, 100 * dens[(group, var, period)] / top,
                             levels=np.linspace(1, 100, 50), cmap="YlOrRd")
            ax.set_xlim(0, 125)
            ax.set_ylim(0.7, 1.0)
            ax.grid(alpha=0.3)
            if r == 0:
                ax.set_title(title, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{row_label}\n\nCorrelation", fontsize=9)
            if r == 3:
                ax.set_xlabel("Distance [km]")
            panel_letter(ax, next(letters))
    cb = fig.colorbar(cf, ax=axes, shrink=0.6, ticks=[0, 20, 40, 60, 80, 100])
    cb.set_label("Relative density (%)")
    save(fig, "fig7_spatial_correlation.png")


#%% Figure 8: weekly cross-site temperature-precipitation correlation by month
fig, axes = plt.subplots(2, 1, figsize=(10, 9), constrained_layout=True)
h = grouped_boxplot(axes[0], [("Reference (historical)", COLORS["ref"], G["ref"].tp_df("ref"), "r"),
                              ("GCMs", COLORS["gcm"], G["gcm"].tp_df("near"), "r"),
                              ("Generated", COLORS["trans"], G["trans"].tp_df("near"), "r")])
grouped_boxplot(axes[1], [("GCMs", COLORS["gcm"], G["gcm"].tp_df("end"), "r"),
                          ("Generated", COLORS["trans"], G["trans"].tp_df("end"), "r")])
for ax, title, letter in [(axes[0], NEAR_LABEL, "a"), (axes[1], END_LABEL, "b")]:
    ax.set_title(title)
    ax.set_ylabel("T-P correlation")
    ax.set_ylim(-1.0, 0.8)
    panel_letter(ax, letter)
axes[1].set_xlabel("Month")
fig.legend(handles=h, loc="outside upper center", ncol=3, frameon=False)
save(fig, "fig8_tp_correlation.png")


#%% Figure 9: weekly WEAP streamflow at Rio Maipo at Las Hualtatas by month (whiskers: min to max)
if not {"gcm", "transient"} <= set(W):
    print("Figure 9: no WEAP results in outputs/WEAP_*/; skipped")
else:
    has_stat = "stationary" in W
    n_rows = 3 if has_stat else 2
    fig, axes = plt.subplots(n_rows, 1, figsize=(10, 3.6 * n_rows), sharey=True, constrained_layout=True)
    first = 0
    if has_stat:
        # Historical reference run: the 1980-2019 rows, identical in every stationary run
        S = W["stationary"]
        m = (S["years"] >= WEAP_REF_PERIOD[0]) & (S["years"] <= WEAP_REF_PERIOD[1])
        ref = pd.DataFrame({"month": week_to_month(S["years"][m], S["weeks"][m]), "Q": S["flow"][m][:, 0]})
        grouped_boxplot(axes[0], [("Reference (historical)", COLORS["ref"], ref, "Q"),
                                  ("Stationary k-NN", COLORS["stat"], weap_monthly(S, STATIONARY_PERIOD), "Q")],
                        whis=(0, 100))
        print(f"Figure 9: {S['flow'].shape[1]} stationary WEAP runs")
        first = 1
    for ax, period, title in [(axes[first], NEAR_TERM, NEAR_LABEL), (axes[first + 1], END_OF_CENTURY, END_LABEL)]:
        grouped_boxplot(ax, [("GCM (downscaled)", COLORS["gcm"], weap_monthly(W["gcm"], period), "Q"),
                             ("Transient", COLORS["trans"], weap_monthly(W["transient"], period), "Q")],
                        whis=(0, 100))
        ax.set_title(title)
    for ax, letter in zip(axes, "abc"):
        ax.set_ylabel("Streamflow (m\u00b3/s)")
        panel_letter(ax, letter)
    axes[-1].set_xlabel("Month")
    legend = ([("ref", "Reference (historical)"), ("stat", "Stationary k-NN")] if has_stat else []) + \
             [("gcm", "GCM (downscaled)"), ("trans", "Transient")]
    fig.legend(handles=[Patch(facecolor=COLORS[k], edgecolor="black", label=l) for k, l in legend],
               loc="outside lower center", ncol=len(legend), frameon=False)
    save(fig, "fig9_streamflow.png")

