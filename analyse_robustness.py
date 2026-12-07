"""Paired scenario diagnostics; descriptive ranges, not confidence intervals."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
KEY = ['budget_multiplier', 'delay_days', 'line_fee_usd', 'seed']

def analyse(runs):
    if runs.duplicated(KEY + ['policy']).any():
        raise ValueError('Duplicate scenario/policy/seed')
    baseline = runs[runs.policy.eq('Timing-aware ABC')]
    candidates = runs[~runs.policy.eq('Timing-aware ABC')]
    paired = candidates.merge(baseline, on=KEY, how='left', suffixes=('', '_abc'), validate='many_to_one', indicator=True)
    if not paired['_merge'].eq('both').all():
        raise ValueError('Missing matched ABC baseline')
    paired['fill_gain_pp'] = paired.fill_rate_pct - paired.fill_rate_pct_abc
    paired['outlay_change_usd'] = paired.total_spend_usd - paired.total_spend_usd_abc
    paired['inventory_change_usd'] = paired.average_inventory_usd - paired.average_inventory_usd_abc
    paired['loss_proxy_change_usd'] = paired.loss_proxy_usd - paired.loss_proxy_usd_abc
    paired['service_win'] = paired.fill_gain_pp > 0
    paired['service_win_without_more_outlay'] = paired.service_win & (paired.outlay_change_usd <= 0.01)
    grouped = paired.groupby(['policy'] + KEY[:-1], as_index=False).agg(
        seeds=('seed', 'nunique'), fill_gain_mean_pp=('fill_gain_pp', 'mean'),
        fill_gain_min_pp=('fill_gain_pp', 'min'), fill_gain_max_pp=('fill_gain_pp', 'max'),
        outlay_change_mean_usd=('outlay_change_usd', 'mean'),
        inventory_change_mean_usd=('inventory_change_usd', 'mean'),
        loss_proxy_change_mean_usd=('loss_proxy_change_usd', 'mean'),
        service_wins=('service_win', 'sum'),
        service_wins_without_more_outlay=('service_win_without_more_outlay', 'sum'))
    return paired, grouped

if __name__ == '__main__':
    pairs, summary = analyse(pd.read_csv(ROOT / 'results_v3/runs.csv'))
    assert len(pairs) == 72 and len(summary) == 24
    assert summary.seeds.eq(3).all()
    pairs.to_csv(ROOT / 'results_v3/paired_policy_diagnostics.csv', index=False)
    summary.to_csv(ROOT / 'dashboard_data/robustness_metrics.csv', index=False)
    capped = summary[summary.policy.eq('ABC-spend-capped optimiser')]
    print(capped.to_string(index=False))
    print('Ranges describe three lead-time seeds on one demand history, not statistical confidence intervals.')
