"""Tests of the six environmental factors within each measurement method (mentioned in the Results of the paper; the table is in expected_output/within_method_tests.csv).

Usage:  python analysis/within_method_tests.py [output csv]      (default: results/within_method_tests.csv)
For every method category with at least 20 records: Kruskal-Wallis test (geology, climate zone; groups with at
least 3 values) and Spearman correlation (continuous factors; at least 8 values), for records and for lake medians.
p_BH: Benjamini-Hochberg adjustment over all tests of the same level. Effect size: eta2H or rho squared.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gwdata import load

ROOT = Path(__file__).resolve().parent.parent
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'results' / 'within_method_tests.csv'
out.parent.mkdir(parents=True, exist_ok=True)
m, _ = load()
d = m.dropna(subset=['method', 'GW_merged']).copy()
print('records with method and discharge:', len(d), '| lakes:', d.lake_id.nunique())
CAT = ['geology_group', 'broad_climate']
CON = {'Lake depth': 'lake depth (m)', 'Latitude': 'latitude', 'Temperature': 'temperature_calculated', 'Precipitation': 'precipitation_calculated'}


def kw(s, col, minn=3):
    s = s.dropna(subset=[col]); g = [v.GW_merged.values for _, v in s.groupby(col) if len(v) >= minn]
    if len(g) < 2: return None
    H, p = stats.kruskal(*g); n = sum(map(len, g)); k = len(g)
    return dict(stat=f'H={H:.2f}', p=p, eff=max((H - k + 1) / (n - k), 0), n=n, k=k)


def sp(s, col):
    s = s.dropna(subset=[col])
    if len(s) < 8: return None
    r, p = stats.spearmanr(s[col], s.GW_merged); return dict(stat=f'rho={r:+.2f}', p=p, eff=r * r, n=len(s))


rows = []
for meth, s in d.groupby('method'):
    if len(s) < 20: continue
    lakes = s.groupby('lake_id').agg(GW_merged=('GW_merged', 'median'), **{c: (c, 'first') for c in CAT + list(CON.values())})
    for level, df in (('record', s), ('lake', lakes)):
        for c in CAT:
            r = kw(df, c)
            if r: rows.append(dict(level=level, method=meth, factor=c, **r))
        for name, c in CON.items():
            r = sp(df, c)
            if r: rows.append(dict(level=level, method=meth, factor=name, **r))
R = pd.DataFrame(rows)
R = pd.concat([R[R.level == lv] for lv in ('record', 'lake')])
for lv in ['record', 'lake']:
    i = R.level == lv; R.loc[i, 'p_BH'] = multipletests(R.loc[i, 'p'], method='fdr_bh')[1]
R['factor'] = R.factor.replace({'geology_group': 'Geology', 'broad_climate': 'Climate zone'})
pd.set_option('display.width', 200); pd.set_option('display.max_rows', 200)
print(R.round(4).to_string(index=False))
R.to_csv(out, index=False); print('saved', out)
print(d.groupby('method').agg(n=('GW_merged', 'size'), lakes=('lake_id', 'nunique'), median=('GW_merged', 'median')).round(3))
