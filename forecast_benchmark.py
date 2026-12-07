"""Score every forecast candidate on the validation and test splits, then pick on validation.

  python forecast_benchmark.py config.json --method "ETS damped"   # score one method (run several in parallel)
  python forecast_benchmark.py config.json --merge                 # combine partial files, choose on validation

Selection uses the validation split ONLY. Test-split numbers are reported, never used to choose.
Partial files go to forecast_benchmarks/; this never overwrites results/ or results_v3/.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import run_project as previous
from core import forecast, ALL_METHODS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'forecast_benchmarks'

def score(config_name, method):
    config = json.loads((ROOT / config_name).read_text())
    OUT.mkdir(exist_ok=True)
    previous.OUT = OUT  # prepare() writes helper files here, not into results/
    _, items, _, po, dates, y, weeks, pools, initial, budget, _, _, _ = previous.prepare(config)
    validation = pd.date_range(config['validation_start'], config['validation_end'], freq='W-MON', inclusive='left')
    test = pd.date_range(config['evaluation_start'], config['evaluation_end'], freq='W-MON')
    rows = []
    for split, origins in [('validation', validation), ('test', test)]:
        error = bias = units = 0.0
        for day in origins:
            t = dates.get_loc(day)
            pred = forecast(y[:t], method) * 7
            actual = y[t:t+7].sum(axis=0)
            error += np.abs(pred - actual).sum(); bias += (pred - actual).sum(); units += actual.sum()
        rows.append({'split': split, 'method': method, 'wape_pct': error/units*100, 'bias_pct': bias/units*100, 'weeks': len(origins)})
    stem = Path(config_name).stem
    pd.DataFrame(rows).to_csv(OUT / f'{stem}__{method.replace(" ", "_")}.csv', index=False)
    print(method, rows)

def merge(config_name):
    stem = Path(config_name).stem
    parts = [pd.read_csv(OUT / f'{stem}__{m.replace(" ", "_")}.csv') for m in ALL_METHODS if (OUT / f'{stem}__{m.replace(" ", "_")}.csv').exists()]
    df = pd.concat(parts, ignore_index=True)
    best = df[df.split.eq('validation')].sort_values('wape_pct').iloc[0].method
    df['chosen_on_validation'] = df.method.eq(best)
    df.to_csv(ROOT / f'forecast_benchmarks_expanded.csv', index=False)
    print(df.to_string()); print('chosen on validation:', best)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('config'); ap.add_argument('--method'); ap.add_argument('--merge', action='store_true')
    a = ap.parse_args()
    merge(a.config) if a.merge else score(a.config, a.method)
