"""Figures 1-7 of the paper.

Usage:  python figures/make_figures.py [output folder]      (default: results/figures)
Reads   the published dataset in data/ (through analysis/gwdata.py), the Koppen-Geiger raster of Beck et al. (2023)
        and the Natural Earth 1:110m land outline in reference_data/.
Needs   pandas, numpy, scipy, matplotlib, pillow, pyshp.
Font    Arial where installed, otherwise Liberation Sans or DejaVu Sans.
Effect size for Kruskal-Wallis tests: H-based eta squared, (H - k + 1)/(n - k).
Format  Limnology and Oceanography: at most 5 in wide, all text larger than 8 pt, lower-case panel letters outside the upper left corner.
"""
import glob, os, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, shapefile
from matplotlib import font_manager as fm
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image
from scipy import stats

Image.MAX_IMAGE_PIXELS = None
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'analysis'))
from gwdata import load
REF = ROOT / 'reference_data'
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'results' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
for f in glob.glob('/usr/share/fonts/truetype/liberation*/LiberationSans-*.ttf'):
    fm.fontManager.addfont(f)

CLIM = {'Tropical': '#2E8B57', 'Arid': '#F2D675', 'Temperate': '#B5DE9A', 'Continental': '#A9C9E8', 'Polar': '#EFEFEF'}
METHOD_COL = {'Seepage meter': '#0072B2', 'Radioactive tracers': '#D55E00', 'Water budget': '#009E73',
              'Numerical models': '#CC79A7', 'Major ions': '#E69F00', "Darcy's Law": '#56B4E9',
              'Stable isotopes': '#F0E442', 'Other': '#999999'}
MAP = {'Seepage meter': 'Seepage meter', 'Radioactive Elements': 'Radioactive tracers', 'Major Ions': 'Major ions',
       'Stable Isotopes': 'Stable isotopes', 'Water Budget': 'Water budget', 'Darcy': "Darcy's Law",
       'GW Model': 'Numerical models', 'GW-SW': 'Numerical models'}
QL = 'Groundwater discharge (cm d$^{-1}$)'


def style(frame='open'):
    boxed = frame == 'boxed'
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
        'font.size': 10, 'axes.labelsize': 10, 'axes.titlesize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'legend.fontsize': 9, 'legend.frameon': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight',
        'axes.spines.top': boxed, 'axes.spines.right': boxed, 'xtick.direction': 'out', 'ytick.direction': 'out',
        'axes.grid': False, 'pdf.fonttype': 42})


def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=12, fontweight='bold', ha='left', va='bottom')  # lower-case letter outside the upper left corner


def kw(sub, col):
    g = [v.GW_merged.values for _, v in sub.groupby(col)]
    H, p = stats.kruskal(*g); k = len(g); n = sum(map(len, g))
    return H, p, k, n, (H - k + 1) / (n - k)


def violins(ax, groups, labels, colors):
    """Violins and points for values > 0 on a log axis; median and IQR from all values of each group."""
    rng = np.random.default_rng(1)
    L = [np.log10(np.asarray(g)[np.asarray(g) > 0]) for g in groups]
    vp = ax.violinplot(L, positions=range(1, len(L) + 1), showextrema=False, widths=0.8)
    for b, c in zip(vp['bodies'], colors):
        b.set_facecolor(c); b.set_edgecolor('0.25'); b.set_alpha(0.75); b.set_linewidth(0.5)
    for i, (l, g) in enumerate(zip(L, groups), 1):
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(l)), l, s=4, color='0.15', alpha=0.55, zorder=3, linewidths=0)
        q1, med, q3 = [np.log10(v) if v > 0 else l.min() for v in np.percentile(np.asarray(g), [25, 50, 75])]
        ax.vlines(i, q1, q3, color='black', linewidth=2, zorder=4)
        ax.scatter([i], [med], s=16, color='white', edgecolor='black', linewidth=0.7, zorder=5)
    lo = int(np.floor(min(l.min() for l in L))); hi = int(np.ceil(max(l.max() for l in L)))
    names = {-3: '0.001', -2: '0.01', -1: '0.1', 0: '1', 1: '10', 2: '100', 3: '1000'}
    ax.set_yticks(range(lo, hi + 1)); ax.set_yticklabels([names.get(t, f'$10^{{{t}}}$') for t in range(lo, hi + 1)])
    ax.set_ylim(lo - 0.2, hi + 0.15)
    ax.set_xticks(range(1, len(L) + 1)); ax.set_xticklabels([f'{a} ({len(l)})' for a, l in zip(labels, L)], rotation=35, ha='right', rotation_mode='anchor')
    ax.set_xlim(0.4, len(L) + 0.6); ax.set_ylabel(QL + ', log scale')


def save(fig, name):
    fig.savefig(OUT / name); plt.close(fig); print('saved', OUT / name)


meas, lake_all = load()

# ---------------- Figure 1: map ----------------
# Methods:
# 1. Every lake with coordinates is drawn once, at its position, on the Koppen-Geiger climate zones of Beck et al. (2023).
# 2. Symbol size shows the lake area class; lakes without a reported area are triangles.
# 3. Symbol shading shows the class of the lake's discharge (median of its records used in the statistics); lakes without such a value are crosses.
# 4. Panels (b) and (c) repeat the same symbols for North America and Europe at a larger map scale; no lake is moved or left out.
style('boxed')
lake = lake_all.dropna(subset=['latitude', 'longitude'])
K = np.array(Image.open(REF / 'koppen_geiger_0p1.tif'))
# broad zones from the class numbers of Beck et al. (2023): 1-3 A, 4-7 B, 8-16 C, 17-28 D, 29-30 E
Z = np.zeros_like(K); Z[(K >= 1) & (K <= 3)] = 1; Z[(K >= 4) & (K <= 7)] = 2; Z[(K >= 8) & (K <= 16)] = 3
Z[(K >= 17) & (K <= 28)] = 4; Z[K >= 29] = 5
segs = []
for sh in shapefile.Reader(str(REF / 'naturalearth_110m/ne_110m_land.shp')).shapes():
    pts = np.array(sh.points); parts = list(sh.parts) + [len(pts)]
    segs += [pts[parts[i]:parts[i + 1]] for i in range(len(parts) - 1)]
QSH = ['#FFFFFF', '#BDBDBD', '#636363', '#000000']   # discharge class of the lake (its value in lake_level_data), white to black
bins = [0, 1, 100, 10000, np.inf]; labs = ['< 1', '1–100', '100–10,000', '≥ 10,000']; sizes = [8, 16, 34, 64]
cls = pd.cut(lake.area_final_km2, bins, labels=False, right=False); has = lake.GW_merged.notna()
WORLD = (-180, 180, -58, 84); NAM = (-128, -62, 24, 60); EUR = (-12, 42, 35, 71)   # lon min, lon max, lat min, lat max


def draw_map(ax, box):
    ax.imshow(Z, extent=[-180, 180, -90, 90], cmap=ListedColormap(['white'] + list(CLIM.values())), vmin=0, vmax=5,
              interpolation='nearest', zorder=0)
    ax.add_collection(LineCollection(segs, colors='0.35', linewidths=0.3, zorder=1))
    ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3]); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    q_ = []
    for i in np.argsort(-lake.area_final_km2.fillna(0).values):  # large symbols first, small ones on top
        r = lake.iloc[i]; c = cls.iloc[i]; f = has.iloc[i]
        if not f:
            ax.scatter(r.longitude, r.latitude, marker='x', s=20, color='black', linewidth=1.0, zorder=5, clip_on=True); continue
        q = r.GW_merged; k = 0 if q < 0.1 else 1 if q < 1 else 2 if q < 10 else 3; q_.append(k)
        kwargs = dict(facecolor=QSH[k], edgecolor='black', linewidth=0.5, clip_on=True)
        if np.isnan(c): ax.scatter(r.longitude, r.latitude, marker='^', s=24, zorder=4, **kwargs)  # area not reported: triangle
        else: ax.scatter(r.longitude, r.latitude, s=sizes[int(c)] + 4, zorder=3, **kwargs)
    return q_


fig = plt.figure(figsize=(5.0, 5.05))
W = 0.90; x0 = 0.07                                                     # width of the map block and its left edge (figure fractions)
hw = W * 5.0 * (WORLD[3] - WORLD[2]) / (WORLD[1] - WORLD[0]) / 5.05      # height of the world map for equal degree scale
gap = 0.03; wb = (W - gap) * (NAM[1] - NAM[0]) / ((NAM[1] - NAM[0]) + (EUR[1] - EUR[0]) * (NAM[3] - NAM[2]) / (EUR[3] - EUR[2]))
hz = wb * 5.0 * (NAM[3] - NAM[2]) / (NAM[1] - NAM[0]) / 5.05; wc = W - gap - wb    # both zoom panels get the same height
ytop = 0.965 - hw; yz = ytop - 0.045 - hz
axw = fig.add_axes([x0, ytop, W, hw]); axb = fig.add_axes([x0, yz, wb, hz]); axc = fig.add_axes([x0 + wb + gap, yz, wc, hz])
qcl = draw_map(axw, WORLD); draw_map(axb, NAM); draw_map(axc, EUR)
for box, lab in ((NAM, 'b'), (EUR, 'c')):
    axw.add_patch(plt.Rectangle((box[0], box[2]), box[1] - box[0], box[3] - box[2], fill=False, edgecolor='black', linewidth=0.8, zorder=6))
    axw.text(box[0], box[3] + 1.5, lab, fontsize=9, fontweight='bold', va='bottom', ha='left', zorder=7)
for ax_, lab in ((axw, 'a'), (axb, 'b'), (axc, 'c')):
    ax_.text(-0.012, 1.0, lab, transform=ax_.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='right')
print('Fig 1: lakes per discharge class (<0.1, 0.1-1, 1-10, >=10):', [qcl.count(k) for k in range(4)], '; below zero:', int((lake.GW_merged < 0).sum()),
      '; no value:', int((~has).sum()), '; area not reported:', int(lake.area_final_km2.isna().sum()))
inb = lambda b: int(((lake.longitude >= b[0]) & (lake.longitude <= b[1]) & (lake.latitude >= b[2]) & (lake.latitude <= b[3])).sum())
print('Fig 1: lakes inside panel b (North America):', inb(NAM), '; inside panel c (Europe):', inb(EUR), '; all lakes drawn:', len(lake))
lk = dict(loc='upper left', ncol=6, columnspacing=0.7, handletextpad=0.25, borderaxespad=0, handlelength=0.9, bbox_transform=fig.transFigure)
T = lambda s: Line2D([], [], ls='', label=s)
yl = yz - 0.012
fig.add_artist(fig.legend(handles=[T('Climate zone:')] + [Patch(facecolor=c, edgecolor='0.35', linewidth=0.4, label=k)
                                                          for k, c in CLIM.items()], bbox_to_anchor=(x0 - 0.02, yl), **lk))
h2 = [T('Lake area (km²):')] + [Line2D([], [], marker='o', ls='', markersize=np.sqrt(s), markerfacecolor='0.75',
                                       markeredgecolor='black', label=l) for s, l in zip(sizes, labs)]
h2.append(Line2D([], [], marker='^', ls='', markersize=5.5, markerfacecolor='0.75', markeredgecolor='black', label='no area'))
fig.add_artist(fig.legend(handles=h2, bbox_to_anchor=(x0 - 0.02, yl - 0.047), **lk))
fig.legend(handles=[T('Discharge (cm d$^{-1}$):')] + [Patch(facecolor=c_, edgecolor='black', linewidth=0.5, label=l_) for c_, l_ in zip(QSH, ['< 0.1', '0.1–1', '1–10', '≥ 10'])]
           + [Line2D([], [], marker='x', ls='', markersize=4.5, color='black', label=f'no value (n = {int((~has).sum())})')], bbox_to_anchor=(x0 - 0.02, yl - 0.094), **lk)
save(fig, 'Figure1.png')

# ---------------- Figure 2: methods, lake size, climate ----------------
style('open')
fig = plt.figure(figsize=(5.0, 5.2)); gs = fig.add_gridspec(2, 2, hspace=0.95, wspace=0.42)
ax = fig.add_subplot(gs[0, :])
c = meas['method'].dropna().value_counts(); c = c.reindex([k for k in c.index if k != 'Other'] + ['Other'])
ax.bar(range(len(c)), 100 * c.values / c.sum(), color=[METHOD_COL[k] for k in c.index], edgecolor='0.25', linewidth=0.5, width=0.65)
ax.set_xticks(range(len(c))); ax.set_xticklabels(list(c.index), rotation=35, ha='right', rotation_mode='anchor')
ax.set_ylabel('Share of records (%)'); ax.set_ylim(0, 25); panel_letter(ax, 'a', dx=-0.12)
print('Fig 2a n =', int(c.sum()), c.to_dict())
ax = fig.add_subplot(gs[1, 0])
abins = [0, 0.1, 1, 10, 100, 1000, 10000, np.inf]; alabs = ['< 0.1', '0.1–1', '1–10', '10–100', '100–1k', '1k–10k', '≥ 10k']
ar = lake_all.area_final_km2.dropna(); cnt = pd.cut(ar, bins=abins, labels=alabs, right=False).value_counts().reindex(alabs)
ax.bar(alabs, 100 * cnt.values / len(ar), color=plt.cm.Blues(np.linspace(0.25, 0.95, len(alabs))), edgecolor='0.25', linewidth=0.5, width=0.7)
ax.set_ylabel('Share of lakes (%)'); ax.set_xlabel('Lake surface area (km²)'); ax.set_ylim(0, 50)
plt.setp(ax.get_xticklabels(), rotation=40, ha='right', rotation_mode='anchor'); panel_letter(ax, 'b', dx=-0.3)
print('Fig 2b n =', len(ar), cnt.to_dict())
ax = fig.add_subplot(gs[1, 1])
v = lake_all.broad_climate.value_counts().reindex(list(CLIM))
ax.bar(list(CLIM), 100 * v.values / v.sum(), color=list(CLIM.values()), edgecolor='0.25', linewidth=0.5, width=0.7)
ax.set_xlabel('Climate zone'); ax.set_ylabel('Share of lakes (%)'); ax.set_ylim(0, 50)
plt.setp(ax.get_xticklabels(), rotation=40, ha='right', rotation_mode='anchor'); panel_letter(ax, 'c', dx=-0.3)
print('Fig 2c n =', int(v.sum()), v.to_dict())
save(fig, 'Figure2.png')

# ---------------- Figure 3: geology ----------------
style('open')
sub = meas.dropna(subset=['GW_merged', 'geology_group'])
order = ['Glacial sediments', 'Volcanic', 'Sedimentary (siliciclastic)', 'Carbonate/evaporite', 'Crystalline/metamorphic']
H, p, k, n, eta = kw(sub, 'geology_group')
fig, ax = plt.subplots(figsize=(5.0, 3.3))
violins(ax, [sub.loc[sub.geology_group == g, 'GW_merged'].values for g in order],
        ['Glacial sediments', 'Volcanic', 'Siliciclastic', 'Carbonate/evaporite', 'Crystalline/metamorphic'], ['#8FB8C9', '#B5651D', '#E3C16F', '#C9D7A5', '#9E8FB2'])
ax.text(1, 1.02, f'H = {H:.2f}, df = {k - 1}, p = {p:.3f}, $\\eta^2_H$ = {eta:.3f}', transform=ax.transAxes, ha='right', va='bottom', fontsize=9)
print(f'Fig 3: H = {H:.2f}, p = {p:.3f}, eta2H = {eta:.3f}, n = {n}')
save(fig, 'Figure3.png')

# ---------------- Figure 4: effect sizes ----------------
rows = []
for lab, col in [('Geology', 'geology_group'), ('Climate zone', 'broad_climate')]:
    H, p, k, n, e = kw(meas.dropna(subset=['GW_merged', col]), col); rows.append((lab, max(0, e), p, n))
for lab, col in [('Lake depth', 'lake depth (m)'), ('Latitude', 'latitude'), ('Temperature', 'temperature_calculated'),
                 ('Precipitation', 'precipitation_calculated')]:
    s = meas.dropna(subset=['GW_merged', col]); r, p = stats.spearmanr(s[col], s.GW_merged); rows.append((lab, r * r, p, len(s)))
rows = sorted(rows, key=lambda r: r[1])
H, p, k, n, e = kw(meas.dropna(subset=['GW_merged', 'method']), 'method'); mrow = ('Method (for\ncomparison)', e, p, n)
for r in rows + [mrow]: print('Fig 4:', r[0].replace('\n', ' '), f'effect = {r[1]:.3f}, p = {r[2]:.4f}, n = {r[3]}')
ACC = '#1B6F78'
style('open'); fig, ax = plt.subplots(figsize=(5.0, 3.0))
y = list(range(len(rows))) + [len(rows) + 0.6]
for yi, (lab, ef, pv, nn) in zip(y, rows + [mrow]):
    sig = pv < 0.05; ism = lab.startswith('Method'); w = max(ef, 0.0012)  # a zero effect keeps a thin stub
    ax.barh(yi, w, height=0.6, facecolor=('#C9C9C9' if ism else ACC) if sig else 'white', edgecolor='0.35' if ism else ACC, linewidth=1.0, hatch='///' if ism else None)
    ptxt = 'p < 0.001' if pv < 0.001 else f'p = {pv:.3f}' if pv < 0.1 else f'p = {pv:.2f}'
    ax.text(w + 0.004, yi, f'{ptxt}, n = {nn}', va='center', ha='left', fontsize=9)
ax.axhline(len(rows) - 0.2, color='0.6', linewidth=0.6, linestyle=':')
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows + [mrow]], fontsize=9); ax.set_xlim(0, 0.3)
ax.set_xlabel('Effect size ($\\eta^2_H$ or $\\rho^2$)')
ax.legend(handles=[Patch(facecolor=ACC, edgecolor=ACC, label='p < 0.05'), Patch(facecolor='white', edgecolor=ACC, label='p ≥ 0.05')], loc='lower right', bbox_to_anchor=(1, 0.08))
save(fig, 'Figure4.png')

# ---------------- Figure 7: water and solute budgets ----------------
def pct(v):
    if pd.isna(v): return np.nan
    s = str(v).strip().rstrip('%')
    if '-' in s and not s.startswith('-'):
        a, b = s.split('-', 1)
        try: return (float(a) + float(b)) / 2  # reported range: midpoint
        except ValueError: return np.nan
    try: return float(s)
    except ValueError: return np.nan

wb = lake_all['GW % from total water budget'].apply(pct).dropna(); f = np.clip(wb.values / 100, 0, 1); nw = len(wb)
bbins = [-0.001, 1, 5, 15, 50, 100.001]
cats = ['Minimal (< 1%)', 'Low (1–5%)', 'Moderate (5–15%)', 'High (15–50%)', 'Critical (> 50%)']
CC = ['#FFFFCC', '#A1DAB4', '#41B6C4', '#2C7FB8', '#253494']
share = lambda c: pd.cut(100 * f * c / (f * c + 1 - f), bins=bbins, labels=cats).value_counts().reindex(cats).values
S = {c: share(c) for c in (1, 10, 100)}
print('Fig 7: n =', nw, {c: v.tolist() for c, v in S.items()})
style('open'); fig, (a, b) = plt.subplots(1, 2, figsize=(5.0, 3.0), gridspec_kw=dict(wspace=0.55, width_ratios=[1.25, 1]))
a.bar(range(5), 100 * S[1] / nw, color=CC, edgecolor='0.25', linewidth=0.5, width=0.7)
a.set_xticks(range(5)); a.set_xticklabels(['< 1', '1–5', '5–15', '15–50', '> 50'], fontsize=8.5)
a.set_ylabel('Share of lakes (%)'); a.set_xlabel('Groundwater contribution to\nthe water budget (%)', fontsize=9); a.set_ylim(0, 50); panel_letter(a, 'a', dx=-0.3)
for j, c in enumerate((1, 10, 100)):
    bot = 0
    for i in range(5):
        h = 100 * S[c][i] / nw; b.bar(j, h, bottom=bot, color=CC[i], edgecolor='0.25', linewidth=0.5, width=0.7)
        if h >= 7: b.text(j, bot + h / 2, f'{h:.0f}', ha='center', va='center', fontsize=9, color='white' if i >= 3 else 'black')
        bot += h
b.set_xticks(range(3)); b.set_xticklabels(['1 ×', '10 ×', '100 ×'])
b.set_xlabel('Solute concentration\nin groundwater relative\nto surface water', fontsize=9); b.set_ylabel('Share of lakes (%)'); b.set_ylim(0, 100)
fig.legend(handles=[Patch(facecolor=CC[i], edgecolor='0.25', linewidth=0.5, label=cats[i]) for i in range(5)], ncol=3, loc='upper center',
           bbox_to_anchor=(0.5, -0.16), columnspacing=1.0, handlelength=1.0, title='Groundwater contribution to the water budget', title_fontsize=9)
panel_letter(b, 'b', dx=-0.42)
save(fig, 'Figure7.png')

# ---------------- Figure 5: precipitation ----------------
s = meas.dropna(subset=['GW_merged', 'precipitation_calculated']); r, p = stats.spearmanr(s.precipitation_calculated, s.GW_merged)
neg = s.GW_merged < 0
style('open'); fig, ax = plt.subplots(figsize=(4.6, 3.7))
ax.scatter(s.precipitation_calculated[~neg], s.GW_merged[~neg], s=12, color='#8C8C8C', edgecolor='white', linewidth=0.3, alpha=0.9, zorder=3)
ax.scatter(s.precipitation_calculated[neg], s.GW_merged[neg], s=22, marker='v', facecolor='white', edgecolor='#D55E00', linewidth=1.0,
           zorder=4, label=f'net loss (n = {int(neg.sum())})')
ax.set_yscale('symlog', linthresh=0.01, linscale=0.5); ax.axhline(0, color='0.6', linewidth=0.5)
tk = [-1, -0.1, -0.01, 0, 0.01, 0.1, 1, 10, 100]
ax.set_yticks(tk); ax.set_yticklabels(['−1', '−0.1', '−0.01', '0', '0.01', '0.1', '1', '10', '100']); ax.minorticks_off()
ax.set_ylim(-6, 900); ax.set_xlim(-80, 3900); ax.set_xlabel('Mean annual precipitation (mm yr$^{-1}$)'); ax.set_ylabel(QL)
ptxt = 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'
ax.text(1, 1.09, f'$\\rho$ = {r:.2f}, {ptxt}, n = {len(s)}', transform=ax.transAxes, ha='right', va='bottom', fontsize=9)
# summary per precipitation band: every record of the band is used, none is changed or left out
edges = [0, 500, 1000, 1500, 2000, 4000]
for lo_, hi_ in zip(edges[:-1], edges[1:]):
    b = s[(s.precipitation_calculated >= lo_) & (s.precipitation_calculated < hi_)].GW_merged
    q1, med, q3 = b.quantile([0.25, 0.5, 0.75]); xm = (lo_ + min(hi_, 3900)) / 2
    ax.hlines(med, lo_ + 25, min(hi_, 3900) - 25, color='black', linewidth=1.8, zorder=5)
    ax.vlines(xm, q1, q3, color='black', linewidth=0.9, zorder=5)
    ax.text(xm, 1000, f'{len(b)}', ha='center', va='bottom', fontsize=9, clip_on=False)
    print(f'Fig 5 band {lo_}-{hi_} mm: n = {len(b)}, median = {med:.3f}, IQR = {q1:.3f}-{q3:.3f}, min = {b.min():.4f}')
from matplotlib.lines import Line2D as _L
h, l = ax.get_legend_handles_labels()
ax.legend(h + [_L([], [], color='black', linewidth=1.8)], l + ['median and interquartile\nrange per band'], loc='lower right', handlelength=1.2)
print(f'Fig 5: rho = {r:.3f}, p = {p:.2g}, n = {len(s)}')
save(fig, 'Figure5.png')

# ---------------- Figure 6: methods ----------------
sub = meas.dropna(subset=['method', 'GW_merged']); order = sub.groupby('method').GW_merged.median().sort_values().index.tolist()
H, p, k, n, eta = kw(sub, 'method')
style('open'); fig, ax = plt.subplots(figsize=(5.0, 3.4))
violins(ax, [sub.loc[sub.method == g, 'GW_merged'].values for g in order], list(order), [METHOD_COL[o] for o in order])
ptxt = 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'
ax.text(1, 1.02, f'H = {H:.1f}, df = {k - 1}, {ptxt}, $\\eta^2_H$ = {eta:.2f}', transform=ax.transAxes, ha='right', va='bottom', fontsize=9)
print(f'Fig 6: H = {H:.1f}, p = {p:.2g}, eta2H = {eta:.3f}, n = {n}')
save(fig, 'Figure6.png')
