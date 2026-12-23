# TRAMMGEN

**TRA**nsient **M**ulti-site, **M**ulti-variable weather **GEN**erator

This repository contains the code for the manuscript:

**"A stochastic weather generator for multisite, multivariate climate scenarios with transient climate change"** (in preparation)

**Authors:** Keani Willebrand<sup>a</sup>, Mofan Zhang<sup>a</sup>, Sebastián Vicuña<sup>b,c</sup>, Jorge Gironás<sup>b,c,d</sup>, Sarah Fletcher<sup>a,e,*</sup>

<sup>a</sup> Department of Civil and Environmental Engineering, Stanford University, Stanford, CA, USA<br>
<sup>b</sup> Departamento de Ingeniería Hidráulica y Ambiental, Pontificia Universidad Católica de Chile, Santiago, Chile<br>
<sup>c</sup> Centro Interdisciplinario de Cambio Global, Pontificia Universidad Católica de Chile, Santiago, Chile<br>
<sup>d</sup> Centro de Desarrollo Urbano Sustentable (ANID CEDEUS CIN250009), Santiago, Chile<br>
<sup>e</sup> Woods Institute for the Environment, Stanford University, Stanford, CA, USA<br>
<sup>*</sup> Corresponding author

## Overview

TRAMMGEN is a stochastic weather generator that couples k-nearest-neighbor (k-NN) resampling with a transient climate perturbation module derived from an ensemble of global climate models (GCMs). The k-NN component resamples historical observations to produce spatially coherent, multivariate weekly temperature and precipitation sequences. The perturbation module applies time-evolving changes in the mean and variability of these sequences from CMIP6 projections under multiple SSPs. Together they produce transient, multisite climate scenarios.

This repository demonstrates the approach for the upper Maipo Basin in Central Chile. It uses 9 CMIP6 GCMs, 4 SSPs and 3 stochastic replicates per GCM/SSP, for 108 scenarios in total.

## Repository Structure

```
TRAMMGEN/
├── codes/
│   ├── config.py          # settings: paths, GCMs, SSPs, k-NN parameters, random seed
│   ├── knn_transient.py   # scenario generator
│   └── make_plots.py      # manuscript figures
├── data/
│   ├── hist/              # observed weekly temperature and precipitation, 1979-2019
│   ├── gcm/               # weekly GCM series for each model and SSP
│   └── shp/               # WEAP node shapefile (one diagnostic figure only)
├── outputs/               # generated scenarios, plus previously simulated WEAP streamflow results
└── plots/                 # generated figures
```

## Installation

```bash
git clone https://github.com/k-willebrand/TRAMMGEN.git
cd TRAMMGEN
pip install -r requirements.txt
```

## Workflow

**1. Add the input data** to `data/hist/`, `data/gcm/` and `data/shp/`.

**2. Set parameters** in `codes/config.py`. This includes the GCMs, the SSPs, the number of replicates, the k-NN settings and the random seed.

**3. Generate the scenarios**

```bash
python codes/knn_transient.py
```

This creates:
- `outputs/stationary/`: k-NN series without climate change (one temperature and one precipitation file per scenario)
- `outputs/transient/`: the same series with each GCM/SSP's climate change applied
- `outputs/scenario_manifest.csv`: links each transient scenario to its stationary series

Each file has weekly values for 1979–2099: observations for 1979–2019, generated values from 2020 on.

**4. (Optional) Make the figures**

To recreate the manuscript figures comparing the GCMs and the generated scenarios, run:

```bash
python codes/make_plots.py
```

This saves manuscript Figures 3–9 to `plots/`. The streamflow panels (Figure 3c and Figure 9) use the `outputs/` folder's previously simulated WEAP streamflow results for the stationary, GCM and transient scenarios in the upper Maipo Basin (`outputs/WEAP_stationary/`, `outputs/WEAP_gcm/` and `outputs/WEAP_transient/`). This step isn't needed to generate the scenarios.

## Applying TRAMMGEN to Another Basin

1. Replace the files in `data/hist/` with your own weekly observations, and the files in `data/gcm/` with GCM series for the same sites. Each file needs the columns `year, week` (52 weeks per year), followed by one column per site in the same order in every file.
2. In `codes/config.py`, update the file names, the list of GCMs and SSPs, the baseline years, and the period to generate.
3. Run step 3 of the workflow (and step 4 if you want the figures).

The shapefile in `data/shp/` and the WEAP results in `outputs/WEAP_*/` are only used for figures, so you can leave them out.

## Contact

For questions, please contact the corresponding author, Sarah Fletcher.
