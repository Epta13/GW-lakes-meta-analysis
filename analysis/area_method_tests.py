# Lake area versus discharge, and method versus lake area.
# Usage: python analysis/area_method_tests.py
# Records converted from a volumetric discharge with lake area (area_coupled_flag) are excluded throughout.
# Four model specifications for "method after accounting for area" and "area after accounting for method"
# (type II tests, discharge ~ method + log10 area):
#   1 signed log1p discharge, records      2 log10 discharge, records with discharge > 0
#   3 ranked discharge, records            4 lake medians of signed log1p discharge (most frequent method per lake)
import sys
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm, statsmodels.formula.api as smf
from scipy import stats

MAP = {'Seepage meter': 'Seepage meter', 'Radioactive Elements': 'Radioactive tracers', 'Major Ions': 'Major ions',
       'Stable Isotopes': 'Stable isotopes', 'Water Budget': 'Water budget', 'Darcy': "Darcy's Law",
       'GW Model': 'Numerical models', 'GW-SW': 'Numerical models'}

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gwdata import load

for folder in ['published dataset']:
    m, _ = load()
    d = m.dropna(subset=['GW_merged']).copy()
    print('=====', folder, '| records with discharge:', len(d))
    s = d.dropna(subset=['method', 'area_final_km2'])
    H, p = stats.kruskal(*[v.area_final_km2.values for _, v in s.groupby('method')])
    print(f'lake area among methods: H = {H:.1f}, p = {p:.1e}, n = {len(s)}')
    print('median area (km2):', s.groupby('method').area_final_km2.median().round(2).to_dict())
    nc = d[d.area_coupled_flag != True].dropna(subset=['area_final_km2'])
    nc = nc[nc.area_final_km2 > 0]
    r, p = stats.spearmanr(nc.area_final_km2, nc.GW_merged)
    rng = np.random.default_rng(1)
    bs = [stats.spearmanr(nc.area_final_km2.values[i], nc.GW_merged.values[i])[0]
          for i in (rng.integers(0, len(nc), len(nc)) for _ in range(2000))]
    print(f'area vs discharge, not converted: rho = {r:.3f}, p = {p:.3f}, n = {len(nc)}, '
          f'95% bootstrap CI {np.percentile(bs, 2.5):.2f} to {np.percentile(bs, 97.5):.2f}')
    x = nc.dropna(subset=['method']).copy()
    x['la'] = np.log10(x.area_final_km2)
    x['y1'] = np.sign(x.GW_merged) * np.log1p(np.abs(x.GW_merged))
    x['y3'] = x.GW_merged.rank()
    xp = x[x.GW_merged > 0].copy(); xp['y2'] = np.log10(xp.GW_merged)
    lm = x.groupby('lake_id').agg(y1=('y1', 'median'), la=('la', 'first'), method=('method', lambda v: v.mode().iat[0]))
    for name, df, y in [('1 signed log1p, records', x, 'y1'), ('2 log10, records > 0', xp, 'y2'),
                        ('3 ranks, records', x, 'y3'), ('4 lake medians', lm, 'y1')]:
        a = sm.stats.anova_lm(smf.ols(f'{y} ~ C(method) + la', data=df).fit(), typ=2)
        print(f'  {name}: n = {len(df)}, method | area p = {a.loc["C(method)", "PR(>F)"]:.4f}, '
              f'area | method p = {a.loc["la", "PR(>F)"]:.3f}')
