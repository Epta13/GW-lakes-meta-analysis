# Groundwater discharge to lakes: code for the global meta-analysis

Code that reproduces every statistic and figure of the paper

> Lecher, A., Olid, C., Duque, C., Rodellas, V., and Zahajská, P.: Groundwater discharge to lakes: a global synthesis, manuscript in preparation, 2026.

- **Dataset:** Zenodo, https://doi.org/10.5281/zenodo.25557651 (a copy is in `data/`)
- **Archived version of this code:** Zenodo, https://doi.org/10.5281/zenodo.25558305
- **Interactive map of the lakes:** https://epta13.github.io/GW-lakes-meta-analysis/koppen_climate_gw_lakes_interactive_map.html

## Run it

Python 3.10 or later.

```
pip install -r requirements.txt
python run_all.py            # everything; the random forest takes about half an hour
python run_all.py --quick    # without the random forest
```

Text output and tables are written to `results/`, figures to `results/figures/`. `expected_output/` holds the
output of the run behind the paper for comparison. With the package versions in `requirements.txt` the numbers
are identical; the seeded procedures (permutation tests, bootstrap, cross-validation) can differ in the last
digit with other versions.

## What each script produces

| Script | In the paper |
|---|---|
| `analysis/main_statistics.py` | Kruskal-Wallis tests and Spearman correlations of discharge with geology, climate zone, lake depth, latitude, temperature, precipitation, method and lake area (Results; Figs. 3–6) |
| `analysis/method_tests.py` | Factors after accounting for the method: method-median adjustment and within-method permutation test (Supporting Information Table S2) |
| `analysis/area_method_tests.py` | Lake area among methods; method and lake area in four model specifications (Results) |
| `analysis/within_method_tests.py` | Tests within each method category (mentioned in the Results; full table in `expected_output/within_method_tests.csv`) |
| `analysis/random_forest.py` | Random forest model: grouped cross-validation repeated over 100 fold assignments, and permutation importance (Supporting Information) |
| `figures/make_figures.py` | Figures 1–7 |
| `figures/make_supplementary_figures.py` | Figures S1–S4 |
| `docs/make_interactive_map.py` | The interactive map in `docs/` |

## Data

`data/` holds the published dataset (314 records for 209 lakes from 125 publications; 290 records from 202 lakes
have a discharge value used in the statistics). `data/data_dictionary.csv` describes every column.
`analysis/gwdata.py` reads the tables and documents how the column names used in the scripts map to the
published columns.

## Folders

```
analysis/          statistics; gwdata.py loads the data
figures/           figure scripts
data/              copy of the published dataset (CC BY 4.0)
reference_data/    Köppen-Geiger raster (Beck et al., 2023) and Natural Earth land outline, for Figure 1
docs/              interactive map (served by GitHub Pages); method_classification.md: scheme used to record methods at screening
expected_output/   output of the run behind the paper
```

## Licence and citation

Code: MIT (see `LICENSE`). Data: CC BY 4.0. To cite the code, see `CITATION.cff`; please also cite the paper and the dataset.

Contact: Petra Zahajská, University of Bern (petra.zahajska@unibe.ch)
