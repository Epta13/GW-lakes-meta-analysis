"""Main statistics of the paper: discharge versus geology, climate zone, lake depth, latitude, temperature,
precipitation, measurement method and lake area, for individual records and for lake medians.

Usage:  python analysis/main_statistics.py
Kruskal-Wallis test with the H-based effect size eta2H = (H - k + 1)/(n - k); Spearman correlation with rho squared.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gwdata import load


def kw(df, col, y='GW_merged'):
    s = df.dropna(subset=[col, y]); g = [v[y].values for _, v in s.groupby(col)]
    H, p = stats.kruskal(*g); n = sum(map(len, g)); k = len(g)
    return f'H = {H:.2f}, p = {p:.4f}, eta2H = {(H - k + 1) / (n - k):.3f}, n = {n}'


def sp(df, col, y='GW_merged'):
    s = df.dropna(subset=[col, y]); r, p = stats.spearmanr(s[col], s[y])
    return f'rho = {r:.3f}, rho2 = {r * r:.3f}, p = {p:.4f}, n = {len(s)}'


m, L = load()
CON = ['precipitation_calculated', 'lake depth (m)', 'latitude', 'temperature_calculated']
d = m.dropna(subset=['GW_merged']).copy()
print(f'records: {len(m)}, unique lakes: {len(L)}, publications: {m["pdf file name"].nunique()}')
print(f'records with a discharge value: {len(d)} from {int(L.GW_merged.notna().sum())} lakes; with a method: {int(d.method.notna().sum())}')
print(f'median discharge: {d.GW_merged.median():.3f} cm/day; interquartile range {d.GW_merged.quantile(.25):.3f}-{d.GW_merged.quantile(.75):.3f}')
print('\nRECORDS')
print('geology:      ', kw(d, 'geology_group'), d.groupby('geology_group').GW_merged.median().round(3).to_dict())
print('climate zone: ', kw(d, 'broad_climate'), d.groupby('broad_climate').GW_merged.median().round(3).to_dict())
for c in CON: print(f'{c}:', sp(d, c))
print('method:       ', kw(d, 'method'), d.groupby('method').GW_merged.median().round(3).to_dict())
nc = d[d.area_coupled_flag != True]
print('lake area (records not converted with lake area):', sp(nc, 'area_final_km2'))
print('\nLAKE MEDIANS')
l = L.dropna(subset=['GW_merged'])
print('geology:      ', kw(l, 'geology_group')); print('climate zone: ', kw(l, 'broad_climate'))
for c in CON: print(f'{c}:', sp(l, c))
print('\nPRECIPITATION (Fig. 5)')
hp = d[d.precipitation_calculated > 2000]
print(f'records above 2000 mm/yr: {len(hp)}, lowest discharge {hp.GW_merged.min():.3f}; '
      f'highest precipitation of a record with net loss: {d[d.GW_merged < 0].precipitation_calculated.max():.0f} mm/yr')
