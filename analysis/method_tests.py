"""Are the six environmental factors associated with discharge once the measurement method is accounted for?

Usage:  python analysis/method_tests.py [output csv]      (default: results/method_tests.csv; Supporting Information Table S2)

Two approaches, both on the records with a discharge value and a reported method:
 A  Method-median adjustment: signed log1p discharge minus the median of its method category, then the
    Kruskal-Wallis test (geology, climate zone) or Spearman correlation (continuous factors) on the adjusted values.
 B  Within-method permutation test: the statistic is the sum over the method categories of the within-method
    Kruskal-Wallis H (categorical factors) or of the within-method Spearman rho weighted by the number of records
    (continuous factors). Its null distribution comes from shuffling the factor values among records of the same
    method only (10,000 permutations, fixed seed). One-sided for H, two-sided for rho.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

MAP = {'Seepage meter': 'Seepage meter', 'Radioactive Elements': 'Radioactive tracers', 'Major Ions': 'Major ions',
       'Stable Isotopes': 'Stable isotopes', 'Water Budget': 'Water budget', 'Darcy': "Darcy's Law",
       'GW Model': 'Numerical models', 'GW-SW': 'Numerical models'}
FACTORS = [('Geology', 'geology_group', 'cat'), ('Climate zone', 'broad_climate', 'cat'),
           ('Lake depth', 'lake depth (m)', 'num'), ('Latitude', 'latitude', 'num'),
           ('Temperature', 'temperature_calculated', 'num'), ('Precipitation', 'precipitation_calculated', 'num')]
B = 10000
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gwdata import load
ROOT = Path(__file__).resolve().parent.parent
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'results' / 'method_tests.csv'
out.parent.mkdir(parents=True, exist_ok=True)

m, _ = load()
d = m.dropna(subset=['GW_merged', 'method']).copy()
d['y'] = np.sign(d.GW_merged) * np.log1p(np.abs(d.GW_merged))
d['adj'] = d.y - d.groupby('method').y.transform('median')
rng = np.random.default_rng(20261214)


def kw_H(ry, codes, k):
    """Kruskal-Wallis H from ranks ry and integer group codes (without tie correction, which is constant under permutation)."""
    n = len(ry); cnt = np.bincount(codes, minlength=k); s = np.bincount(codes, weights=ry, minlength=k)
    ok = cnt > 0
    return 12.0 / (n * (n + 1)) * np.sum(s[ok] ** 2 / cnt[ok]) - 3 * (n + 1)


rows = []
for label, col, kind in FACTORS:
    s = d.dropna(subset=[col])
    # A: method-median adjustment
    if kind == 'cat':
        g = [v['adj'].values for _, v in s.groupby(col)]
        H, pA = stats.kruskal(*g); k = len(g); n = len(s); statA = f'H = {H:.2f}'; effA = max(0.0, (H - k + 1) / (n - k))
    else:
        r, pA = stats.spearmanr(s[col], s['adj']); statA = f'rho = {r:+.2f}'; effA = r * r
    # B: within-method permutation test
    strata = []
    for _, v in s.groupby('method'):
        if kind == 'cat':
            if v[col].nunique() < 2 or len(v) <= v[col].nunique():
                continue
            codes = pd.factorize(v[col])[0]
            strata.append((stats.rankdata(v.GW_merged.values), codes, codes.max() + 1))
        else:
            if len(v) < 4 or v[col].nunique() < 2:
                continue
            rx = stats.rankdata(v[col].values); ry = stats.rankdata(v.GW_merged.values)
            strata.append(((rx - rx.mean()) / rx.std(), (ry - ry.mean()) / ry.std(), len(v)))

    def total(perm):
        t = 0.0
        for a, b, c in strata:
            if kind == 'cat':
                t += kw_H(a, rng.permutation(b) if perm else b, c)
            else:
                t += np.sum((rng.permutation(a) if perm else a) * b)  # = n * Spearman rho of the stratum
        return t

    obs = total(False)
    null = np.array([total(True) for _ in range(B)])
    pB = (np.sum(null >= obs) + 1) / (B + 1) if kind == 'cat' else (np.sum(np.abs(null) >= abs(obs)) + 1) / (B + 1)
    n_used = sum(len(a) for a, _, _ in strata)
    rows.append(dict(factor=label, n=len(s), adjustment_statistic=statA, adjustment_effect_size=round(effA, 3),
                     adjustment_p=round(pA, 4), within_method_n=n_used, within_method_methods=len(strata),
                     within_method_permutation_p=round(pB, 4)))
    print(rows[-1])
pd.DataFrame(rows).to_csv(out, index=False)
print('saved', out)
