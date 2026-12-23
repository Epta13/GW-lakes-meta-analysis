"""Runs every analysis and figure script and saves the printed output in results/.

Usage:  python run_all.py            everything (the random forest takes about half an hour)
        python run_all.py --quick    without the random forest
"""
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent; RES = ROOT / 'results'; RES.mkdir(exist_ok=True)
steps = [('data_summary', 'analysis/gwdata.py'), ('main_statistics', 'analysis/main_statistics.py'),
         ('method_tests', 'analysis/method_tests.py'), ('area_method_tests', 'analysis/area_method_tests.py'),
         ('within_method_tests', 'analysis/within_method_tests.py'), ('figures', 'figures/make_figures.py'),
         ('supplementary_figures', 'figures/make_supplementary_figures.py'), ('random_forest', 'analysis/random_forest.py')]
if '--quick' in sys.argv: steps = steps[:-1]
for name, script in steps:
    print('running', script, flush=True)
    r = subprocess.run([sys.executable, str(ROOT / script)], capture_output=True, text=True)
    (RES / f'{name}.txt').write_text(r.stdout + (('\nERRORS\n' + r.stderr) if r.returncode else ''), encoding='utf8')
    if r.returncode: print('  FAILED, see results/' + name + '.txt'); print(r.stderr[-800:])
print('done: text output and tables in results/, figures in results/figures/')
