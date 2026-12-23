"""Writes the interactive map of the 209 lakes (docs/koppen_climate_gw_lakes_interactive_map.html and docs/index.html).

Usage:  python docs/make_interactive_map.py
Reads the published dataset in data/. The page uses Leaflet and OpenStreetMap tiles, loaded from the internet when it is opened.
Marker colour: broad Koppen-Geiger climate zone. Marker fill: median groundwater discharge of the lake in four classes
(as in Fig. 1 of the paper). Click a lake for its records.
"""
import json, re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = pd.read_csv(ROOT / 'data' / 'GW_lakes_records.csv'); L = pd.read_csv(ROOT / 'data' / 'GW_lakes_lakes.csv')
S = pd.read_csv(ROOT / 'data' / 'GW_lakes_sources.csv').set_index('source_id')
fmt = lambda v, nd=2: '–' if pd.isna(v) else (f'{v:.{nd}f}' if abs(v) < 100 else f'{v:.0f}')


def short(sid):
    """First author(s) and year of a source, from its citation."""
    if pd.isna(sid) or sid not in S.index: return 'source not recorded'
    c = S.citation[sid]; au = c.split(':')[0]; first = au.split(',')[0]
    y = re.search(r', (\d{4})\.\s*$', c); y = f' ({y.group(1)})' if y else ''
    if ' and ' not in au: return first + y
    if au.count(',') <= 2 and ', and ' not in au: return f"{first} and {au.split(' and ')[1].split(',')[0]}{y}"
    return f'{first} et al.{y}'


lakes = []
for _, l in L.dropna(subset=['latitude', 'longitude']).iterrows():
    recs = R[R.lake_id == l.lake_id]
    rows = [dict(y=int(r.publication_year) if pd.notna(r.publication_year) else None, m=r.method_category if pd.notna(r.method_category) else 'not reported',
                 q=None if not r.used_in_discharge_statistics or pd.isna(r.gw_discharge_cm_per_day) else round(float(r.gw_discharge_cm_per_day), 4),
                 s=short(r.source_id), d=None if pd.isna(r.doi) else str(r.doi)) for _, r in recs.iterrows()]
    lakes.append(dict(n=l.lake_name_unique, c=l.country, lat=round(float(l.latitude), 5), lon=round(float(l.longitude), 5),
                      z=l.climate_zone_broad, k=None if pd.isna(l.koppen_code) else f'{l.koppen_code} ({l.koppen_description})',
                      g=None if pd.isna(l.geology_group) else l.geology_group, a=fmt(l.lake_area_km2), dp=fmt(l.lake_depth_m, 1),
                      q=None if pd.isna(l.gw_discharge_median_cm_per_day) else round(float(l.gw_discharge_median_cm_per_day), 4),
                      w=fmt(l.gw_share_of_lake_water_budget_pct, 0), r=rows))
print(len(lakes), 'lakes on the map;', sum(x['q'] is not None for x in lakes), 'with a discharge value')

HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Groundwater discharge to lakes: map of the 209 lakes</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
 html, body, #map { height: 100%; margin: 0; font-family: Arial, Helvetica, sans-serif; }
 .legend { background: white; padding: 8px 10px; border-radius: 4px; box-shadow: 0 0 6px rgba(0,0,0,.3); font-size: 12px; line-height: 1.5; max-width: 230px; }
 .legend b { display: block; margin-top: 4px; }
 .sw { display: inline-block; width: 11px; height: 11px; border-radius: 50%; border: 2.5px solid #555; margin-right: 6px; vertical-align: -2px; }
 .pop { font-size: 12px; max-height: 300px; overflow-y: auto; }
 .pop h3 { margin: 0 0 4px; font-size: 14px; }
 .pop table { border-collapse: collapse; margin-top: 6px; }
 .pop td, .pop th { border-top: 1px solid #ddd; padding: 2px 6px 2px 0; text-align: left; vertical-align: top; }
 .title { background: white; padding: 6px 10px; border-radius: 4px; box-shadow: 0 0 6px rgba(0,0,0,.3); font-size: 13px; max-width: 420px; }
</style></head><body><div id="map"></div>
<script>
const LAKES = __DATA__;
const ZONE = {Tropical: '#1B7A47', Arid: '#C99700', Temperate: '#5FA833', Continental: '#3F7FBF', Polar: '#8C8C8C'};
const FILL = ['#FFFFFF', '#BDBDBD', '#636363', '#000000'];
const cls = q => q < 0.1 ? 0 : q < 1 ? 1 : q < 10 ? 2 : 3;
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const map = L.map('map', {worldCopyJump: true}).setView([30, 10], 2);
L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {maxZoom: 14, attribution: '&copy; OpenStreetMap contributors'}).addTo(map);
for (const l of LAKES) {
  const col = ZONE[l.z] || '#555';
  const m = L.circleMarker([l.lat, l.lon], {radius: 7, color: col, weight: 3, fillColor: l.q === null ? '#FFFFFF' : FILL[cls(l.q)], fillOpacity: l.q === null ? 0 : 0.95, dashArray: l.q === null ? '2 3' : null});
  let h = '<div class="pop"><h3>' + esc(l.n) + '</h3>' + esc(l.c || '') + '<br>Climate: ' + esc(l.k || l.z || '–') + '<br>Geology: ' + esc(l.g || '–') +
    '<br>Lake area: ' + l.a + ' km²; depth: ' + l.dp + ' m<br>Median groundwater discharge: <b>' + (l.q === null ? 'no value' : l.q + ' cm/day') + '</b>' +
    (l.w !== '–' ? '<br>Groundwater contribution to the water budget: ' + l.w + ' %' : '') +
    '<table><tr><th>Year</th><th>Method</th><th>cm/day</th><th>Source</th></tr>';
  for (const r of l.r) h += '<tr><td>' + (r.y || '–') + '</td><td>' + esc(r.m) + '</td><td>' + (r.q === null ? '–' : r.q) + '</td><td>' +
    (r.d ? '<a target="_blank" rel="noopener" href="https://doi.org/' + encodeURI(r.d) + '">' + esc(r.s) + '</a>' : esc(r.s)) + '</td></tr>';
  m.bindPopup(h + '</table></div>', {maxWidth: 420}).bindTooltip(esc(l.n)).addTo(map);
}
const lg = L.control({position: 'bottomright'});
lg.onAdd = () => { const d = L.DomUtil.create('div', 'legend');
  d.innerHTML = '<b>Climate zone (ring colour)</b>' + Object.entries(ZONE).map(([k, c]) => '<span class="sw" style="border-color:' + c + '"></span>' + k + '<br>').join('') +
    '<b>Median discharge, cm/day (fill)</b>' + ['&lt; 0.1', '0.1–1', '1–10', '≥ 10'].map((t, i) => '<span class="sw" style="background:' + FILL[i] + '"></span>' + t + '<br>').join('') +
    '<span class="sw" style="border-style:dotted"></span>no value'; return d; };
lg.addTo(map);
const ti = L.control({position: 'topright'});
ti.onAdd = () => { const d = L.DomUtil.create('div', 'title'); d.innerHTML = '<b>Groundwater discharge to lakes</b><br>__N__ lakes of the global meta-analysis (Lecher et al.). Click a lake for its records.'; return d; };
ti.addTo(map);
</script></body></html>
"""
page = HTML.replace('__DATA__', json.dumps(lakes, ensure_ascii=False).replace('</', '<\\/')).replace('__N__', str(len(lakes)))
for name in ('koppen_climate_gw_lakes_interactive_map.html', 'index.html'):
    (Path(__file__).resolve().parent / name).write_text(page, encoding='utf8')
print('saved docs/koppen_climate_gw_lakes_interactive_map.html and docs/index.html,', round(len(page) / 1024), 'kB')
