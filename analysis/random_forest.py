"""Random forest model of discharge from the six environmental factors (Supporting Information, Random forest analysis).

Usage:  python analysis/random_forest.py [number of fold assignments, default 100] [number of permutations, default 99]

1  Records, grouped cross-validation. All records of a lake (or of a publication) are kept in the same fold. The score of
   a single assignment of the groups to the five folds depends noticeably on that assignment, so the cross-validation
   is repeated over many random assignments and the median and range of the scores are reported. Score: Spearman rho
   and R2 between the pooled out-of-fold predictions and the observed signed log1p discharge. Null distribution:
   discharge shuffled among records, each time with a new fold assignment.
2  Random 5-fold cross-validation for records and for lake medians (one fixed assignment).
3  Permutation importance of each factor for classifying records at or above 1.5 cm/day (upper quartile), with the
   lakes kept together, over the same number of fold assignments.
The fold assignments are drawn with numpy only, so they do not depend on the scikit-learn version.
Takes about half an hour with the default settings. Per-assignment scores are saved in results/random_forest_splits.csv.
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import r2_score, roc_auc_score
warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gwdata import load

NSPLIT = int(sys.argv[1]) if len(sys.argv) > 1 else 100
NPERM = int(sys.argv[2]) if len(sys.argv) > 2 else 99
ROOT = Path(__file__).resolve().parent.parent; (ROOT / 'results').mkdir(exist_ok=True)
SIX = ['geology_group', 'broad_climate', 'lake depth (m)', 'latitude', 'temperature_calculated', 'precipitation_calculated']
m, L = load()
d = m.dropna(subset=['GW_merged']).reset_index(drop=True)
d['y'] = np.sign(d.GW_merged) * np.log1p(np.abs(d.GW_merged))
d['paper'] = d.DOI.fillna(d['pdf file name']).fillna(d['lake name'])


def X_of(df, cols=SIX):
    X = df[cols].copy()
    for c in ['geology_group', 'broad_climate']: X[c] = X[c].astype('category').cat.codes
    for c in list(X.columns):
        if X[c].isna().any(): X[c + '_na'] = X[c].isna().astype(int); X[c] = X[c].fillna(X[c].median())
    return X


def group_folds(groups, rng, k=5):
    """Random assignment of whole groups to k folds; returns the fold number of every record."""
    u = np.unique(groups); fold = dict(zip(u[rng.permutation(len(u))], np.arange(len(u)) % k))
    return np.array([fold[g] for g in groups])


def cv_score(X, y, folds):
    pred = np.zeros(len(y))
    for f in np.unique(folds):
        te = folds == f
        pred[te] = RandomForestRegressor(500, min_samples_leaf=2, random_state=42, n_jobs=-1).fit(X[~te], y[~te]).predict(X[te])
    return stats.spearmanr(pred, y)[0], r2_score(y, pred)


X = X_of(d); Xv = X.values; y = d['y'].values; out = []
pr = lambda a: f'median {np.median(a):.3f}, 2.5th-97.5th percentile {np.percentile(a, 2.5):.3f} to {np.percentile(a, 97.5):.3f}, range {np.min(a):.3f} to {np.max(a):.3f}'
print(f'1  grouped cross-validation, {len(d)} records, {NSPLIT} fold assignments, {NPERM} permutations')
for name, col in (('lake', 'lake_id'), ('publication', 'paper')):
    rng = np.random.default_rng(20261215); g = d[col].values
    obs = np.array([cv_score(Xv, y, group_folds(g, rng)) for _ in range(NSPLIT)])
    null = np.array([cv_score(Xv, rng.permutation(y), group_folds(g, rng))[0] for _ in range(NPERM)])
    n95 = np.percentile(null, 95); med = np.median(obs[:, 0])
    print(f'grouped by {name} ({len(np.unique(g))} groups)'); print('   rho:', pr(obs[:, 0])); print('   R2: ', pr(obs[:, 1]))
    print(f'   permutation null of rho: 95th percentile {n95:.3f}; p for the median rho = {(1 + np.sum(null >= med)) / (NPERM + 1):.3f}; '
          f'rho above the 95th percentile of the null in {int(np.sum(obs[:, 0] > n95))} of {NSPLIT} assignments; R2 above 0 in {int(np.sum(obs[:, 1] > 0))}', flush=True)
    out += [dict(grouping=name, assignment=i + 1, rho=a, R2=b) for i, (a, b) in enumerate(obs)]
pd.DataFrame(out).round(4).to_csv(ROOT / 'results' / 'random_forest_splits.csv', index=False)

print('2  random 5-fold cross-validation, records and lake medians')
for lvl, df in (('records', d), ('lakes', L.dropna(subset=['GW_merged']).reset_index(drop=True))):
    yy = np.sign(df.GW_merged) * np.log1p(np.abs(df.GW_merged))
    pred = cross_val_predict(RandomForestRegressor(500, min_samples_leaf=2, random_state=42, n_jobs=-1), X_of(df), yy,
                             cv=KFold(5, shuffle=True, random_state=42))
    r, p = stats.spearmanr(pred, yy); print(lvl, len(df), 'R2 = %.3f, rho = %.3f, p = %.1e' % (r2_score(yy, pred), r, p), flush=True)

print(f'3  permutation importance, records at or above 1.5 cm/day versus the rest, {NSPLIT} fold assignments (lakes kept together)')
hi = (d.GW_merged >= 1.5).astype(int).values; rng = np.random.default_rng(20261216); g = d.lake_id.values
aucs = []; drops = {n: [] for n in SIX}
for _ in range(NSPLIT):
    folds = group_folds(g, rng); pred = np.zeros(len(hi)); dr = {n: [] for n in SIX}
    for f in range(5):
        te = folds == f; mdl = RandomForestClassifier(300, min_samples_leaf=2, random_state=42, n_jobs=-1).fit(X[~te], hi[~te])
        b = roc_auc_score(hi[te], mdl.predict_proba(X[te])[:, 1]); pred[te] = mdl.predict_proba(X[te])[:, 1]
        for n in SIX:
            cols = [c for c in X.columns if c == n or c == n + '_na']; a = []
            for r in range(5):
                Xp = X[te].copy(); Xp[cols] = Xp[cols].values[rng.permutation(len(Xp))]; a.append(roc_auc_score(hi[te], mdl.predict_proba(Xp)[:, 1]))
            dr[n].append(b - np.mean(a))
    aucs.append(roc_auc_score(hi, pred))
    for n in SIX: drops[n].append(np.mean(dr[n]))
print('   AUC (pooled out-of-fold):', pr(aucs))
D = pd.DataFrame(drops); first = D.idxmax(axis=1).value_counts()
for n in SIX: print(f'   {n}: mean drop in AUC {D[n].mean():.3f} (2.5th-97.5th percentile {D[n].quantile(.025):.3f} to {D[n].quantile(.975):.3f}); largest drop in {int(first.get(n, 0))} of {NSPLIT} assignments')
