"""Supplementary Figures S1-S4 of the paper, in the same style as make_figures.py.

Usage:  python figures/make_supplementary_figures.py [output folder]      (default: results/figures)
Reads   the published dataset in data/ (through analysis/gwdata.py). Needs pandas, numpy, scipy, matplotlib.
"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import MaxNLocator
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'analysis'))
from gwdata import load
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'results' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
for f in glob.glob('/usr/share/fonts/truetype/liberation*/LiberationSans-*.ttf'):
    fm.fontManager.addfont(f)
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
    'font.size': 10, 'axes.labelsize': 10, 'axes.titlesize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'legend.fontsize': 9, 'legend.frameon': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight',
    'axes.spines.top': False, 'axes.spines.right': False, 'xtick.direction': 'out', 'ytick.direction': 'out'})
METHOD_COL = {'Seepage meter': '#0072B2', 'Radioactive tracers': '#D55E00', 'Water budget': '#009E73',
              'Numerical models': '#CC79A7', 'Major ions': '#E69F00', "Darcy's Law": '#56B4E9',
              'Stable isotopes': '#F0E442', 'Other': '#999999'}
MAP = {'Seepage meter': 'Seepage meter', 'Radioactive Elements': 'Radioactive tracers', 'Major Ions': 'Major ions',
       'Stable Isotopes': 'Stable isotopes', 'Water Budget': 'Water budget', 'Darcy': "Darcy's Law",
       'GW Model': 'Numerical models', 'GW-SW': 'Numerical models'}
QL = 'Groundwater discharge (cm d$^{-1}$)'


def save(fig, name):
    fig.savefig(OUT / name); plt.close(fig); print('saved', OUT / name)


m, _ = load()

# ---------------- Figure S2: depth, latitude, temperature ----------------
fig, axes = plt.subplots(1, 3, figsize=(5.0, 2.7), sharey=True, gridspec_kw=dict(wspace=0.1))
tk = [-1, -0.1, -0.01, 0, 0.01, 0.1, 1, 10, 100]
for ax, (col, lab), letter in zip(axes, [('lake depth (m)', 'Lake depth (m)'), ('latitude', 'Latitude (°)'),
                                         ('temperature_calculated', 'Temperature (°C)')], 'abc'):
    s = m.dropna(subset=[col, 'GW_merged']); r, p = stats.spearmanr(s[col], s.GW_merged); neg = s.GW_merged < 0
    ax.scatter(s[col][~neg], s.GW_merged[~neg], s=9, color='#4D4D4D', edgecolor='white', linewidth=0.25, alpha=0.85, zorder=3)
    ax.scatter(s[col][neg], s.GW_merged[neg], s=16, marker='v', facecolor='white', edgecolor='#D55E00', linewidth=0.9, zorder=4)
    ax.set_yscale('symlog', linthresh=0.01, linscale=0.5); ax.axhline(0, color='0.6', linewidth=0.5)
    ax.set_yticks(tk); ax.set_yticklabels(['−1', '−0.1', '−0.01', '0', '0.01', '0.1', '1', '10', '100']); ax.minorticks_off()
    ax.set_ylim(-6, 900); ax.set_xlabel(f'{lab}\nn = {len(s)}'); ax.margins(x=0.05)
    ax.set_title(f'$\\rho$ = {r:.2f}\np = {p:.2g}'.replace('-', '−'), fontsize=9, loc='right')
    ax.text(-0.02, 1.03, letter, transform=ax.transAxes, fontsize=12, fontweight='bold', ha='left', va='bottom')
    print(f'S1 {lab}: rho = {r:.3f}, p = {p:.3f}, n = {len(s)}, negative = {int(neg.sum())}')
axes[0].set_ylabel(QL)
save(fig, 'FigureS2.png')

# ---------------- Figure S4: methods by period ----------------
ORDER = ['Seepage meter', 'Radioactive tracers', 'Major ions', 'Stable isotopes', "Darcy's Law", 'Water budget', 'Numerical models', 'Other']
d = m.dropna(subset=['method']).copy()
d['period'] = pd.cut(d.year, [0, 1989, 2010, 3000], labels=['Before 1990', '1990–2010', 'After 2010'])
t = pd.crosstab(d.period, d.method).reindex(columns=ORDER, fill_value=0); share = 100 * t.div(t.sum(1), axis=0)
print('S2 counts per period:', t.sum(1).to_dict()); print(t.to_string())
fig, ax = plt.subplots(figsize=(5.0, 2.6)); left = np.zeros(len(share))
for c in ORDER:
    ax.barh(range(len(share)), share[c], left=left, color=METHOD_COL[c], edgecolor='0.25', linewidth=0.5, label=c)
    for i, (v, l) in enumerate(zip(share[c].values, left)):
        if v >= 8: ax.text(l + v / 2, i, f'{v:.0f}', ha='center', va='center', fontsize=9, color='white' if c in ('Seepage meter', 'Radioactive tracers') else 'black')
    left += share[c].values
ax.set_yticks(range(len(share))); ax.set_yticklabels([f'{p}\n(n = {n})' for p, n in zip(share.index, t.sum(1))], fontsize=9)
ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel('Share of records (%)')
ax.legend(ncol=3, loc='upper center', bbox_to_anchor=(0.4, -0.3), handlelength=1.0, columnspacing=1.0)
save(fig, 'FigureS4.png')

# ---------------- Figure S3: publications per year ----------------
m['paper'] = m['pdf file name'].fillna(m['DOI'])
P = m.groupby('paper').agg(year=('year', 'first'))
P.loc[P.index == '2015_Rosenberry', 'year'] = 2015
P['year'] = P.year.astype(int)
yrs = np.arange(P.year.min(), P.year.max() + 1); cnt = P.year.value_counts().reindex(yrs, fill_value=0)
print('S3 publications:', len(P), 'per decade:', P.year.groupby((P.year // 10) * 10).size().to_dict())
fig, ax = plt.subplots(figsize=(5.0, 2.8))
ax.bar(yrs, cnt.values, color='#BFBFBF', edgecolor='0.25', linewidth=0.5, width=0.8)
y15 = cnt.loc[2015]
ax.bar([2015], [1], bottom=[y15 - 1], color='#4D4D4D', edgecolor='0.25', linewidth=0.5, width=0.8)
ax.annotate('Rosenberry et al. (2015)', xy=(2015, y15), xytext=(1992, cnt.max() + 1.6), fontsize=9,
            arrowprops=dict(arrowstyle='-', color='0.3', lw=0.6))
ax.set_ylim(0, cnt.max() + 3); ax.yaxis.set_major_locator(MaxNLocator(integer=True)); ax.margins(x=0.01)
ax.set_xlabel('Publication year'); ax.set_ylabel('Number of publications')
save(fig, 'FigureS3.png')

# ---------------- Figure S1: distribution of discharge ----------------
d = m.dropna(subset=['GW_merged']); pos = d.GW_merged[d.GW_merged > 0]; med = d.GW_merged.median()
bins = np.arange(np.floor(np.log10(pos.min())), np.ceil(np.log10(pos.max())) + 0.25, 0.25)
fig, ax = plt.subplots(figsize=(4.2, 3.0))
ax.hist(np.log10(pos), bins=bins, color='#BFBFBF', edgecolor='0.25', linewidth=0.5)
ax.axvline(np.log10(med), color='black', linestyle='--', linewidth=0.9)
ax.text(np.log10(med) + 0.12, ax.get_ylim()[1] * 0.93, f'median {med:.2f} cm d$^{{-1}}$', fontsize=9)
tks = list(range(int(bins[0]), int(np.ceil(bins[-1])) + 1))
names = {-3: '0.001', -2: '0.01', -1: '0.1', 0: '1', 1: '10', 2: '100', 3: '1000'}
ax.set_xticks(tks); ax.set_xticklabels([names.get(v, f'$10^{{{v}}}$') for v in tks])
ax.set_xlabel(QL + ', log scale'); ax.set_ylabel('Number of records')
print(f'S4: plotted {len(pos)}, omitted {len(d) - len(pos)}, median {med:.3f}, IQR {d.GW_merged.quantile(.25):.3f}-{d.GW_merged.quantile(.75):.3f}')
save(fig, 'FigureS1.png')
