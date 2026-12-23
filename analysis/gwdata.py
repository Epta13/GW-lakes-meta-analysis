"""Loads the published dataset (data/GW_lakes_records.csv and data/GW_lakes_lakes.csv) for the analysis scripts.

The scripts were written with the working column names of the extraction sheet. load() returns the two tables
with those names, so that the code is the code that produced the paper:

  working name                 column in the published dataset
  GW_merged                    gw_discharge_cm_per_day, only where used_in_discharge_statistics is True (records);
                               gw_discharge_median_cm_per_day (lakes)
  GW method                    gw_method_1 (grouped into eight method categories by METHOD_MAP)
  lake_id                      lake_name_unique
  pdf file name                source_id
  DOI, year                    doi, publication_year
  geology_group                geology_group
  broad_climate                climate_zone_broad
  lake depth (m)               lake_depth_m
  area_final_km2               lake_area_km2
  area_coupled_flag            discharge_derived_from_lake_area
  temperature_calculated       mean_annual_temperature_C
  precipitation_calculated     mean_annual_precipitation_mm
  GW % from total water budget gw_share_of_lake_water_budget_pct (lakes)

Records are returned in the row order of the working table (analysis/analysis_row_order.csv), because the
seeded procedures (permutation tests, bootstrap, cross-validation) depend on the order of the rows.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
METHOD_MAP = {'Seepage meter': 'Seepage meter', 'Radioactive Elements': 'Radioactive tracers', 'Major Ions': 'Major ions',
              'Stable Isotopes': 'Stable isotopes', 'Water Budget': 'Water budget', 'Darcy': "Darcy's Law",
              'GW Model': 'Numerical models', 'GW-SW': 'Numerical models'}


def load(data_dir=None):
    """Return (records, lakes) with the working column names; records also get the column 'method'."""
    d = Path(data_dir) if data_dir else ROOT / 'data'
    R = pd.read_csv(d / 'GW_lakes_records.csv'); L = pd.read_csv(d / 'GW_lakes_lakes.csv')
    order = pd.read_csv(Path(__file__).resolve().parent / 'analysis_row_order.csv')
    R = R.set_index('record_id').loc[order.record_id].reset_index()
    rec = pd.DataFrame({
        'record_id': R.record_id, 'lake name': R.lake_name, 'lake_id': R.lake_name_unique, 'pdf file name': R.source_id,
        'DOI': R.doi, 'year': R.publication_year, 'GW method': R.gw_method_1,
        'GW_merged': R.gw_discharge_cm_per_day.where(R.used_in_discharge_statistics),
        'geology_group': R.geology_group, 'broad_climate': R.climate_zone_broad, 'lake depth (m)': R.lake_depth_m,
        'latitude': R.latitude, 'longitude': R.longitude, 'temperature_calculated': R.mean_annual_temperature_C,
        'precipitation_calculated': R.mean_annual_precipitation_mm, 'area_final_km2': R.lake_area_km2,
        'area_coupled_flag': R.discharge_derived_from_lake_area})
    rec['method'] = rec['GW method'].apply(lambda x: None if pd.isna(x) else METHOD_MAP.get(str(x), 'Other'))
    lakes = pd.DataFrame({
        'lake_id': L.lake_name_unique, 'GW_merged': L.gw_discharge_median_cm_per_day, 'area_final_km2': L.lake_area_km2,
        'latitude': L.latitude, 'longitude': L.longitude, 'broad_climate': L.climate_zone_broad,
        'geology_group': L.geology_group, 'lake depth (m)': L.lake_depth_m,
        'temperature_calculated': L.mean_annual_temperature_C, 'precipitation_calculated': L.mean_annual_precipitation_mm,
        'GW % from total water budget': L.gw_share_of_lake_water_budget_pct})
    return rec, lakes


if __name__ == '__main__':
    r, l = load()
    print(len(r), 'records,', len(l), 'unique lakes (plus one record for a chain of seven lakes),', r['pdf file name'].nunique(), 'publications;',
          int(r.GW_merged.notna().sum()), 'records with a discharge value used in the statistics from',
          int(l.GW_merged.notna().sum()), 'lakes; median', round(r.GW_merged.median(), 3), 'cm/day')
