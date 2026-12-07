"""Audit the saved full experiment; fail rather than publish incomplete results."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).parent
R=ROOT/'results_v3'

def main():
    runs=pd.read_csv(R/'runs.csv');d=pd.read_csv(R/'decision_audit.csv');t=pd.read_csv(R/'daily_trace.csv')
    keys=['policy','budget_multiplier','delay_days','line_fee_usd','seed']
    assert len(runs)==96 and not runs.duplicated(keys).any()
    assert len(d)==96*40 and len(t)==96*224
    assert np.all(d.total_spend_usd<=d.allowed_spend_usd+.01)
    assert np.allclose(d.total_spend_usd,d.goods_usd+d.order_cost_usd)
    assert np.allclose(d.order_cost_usd,d.order_lines*d.line_fee_usd)
    assert np.allclose(t.demand,t.served+t.lost)
    assert np.all(t[['served','lost','inventory_usd']].to_numpy()>=0)
    join=['budget_multiplier','delay_days','line_fee_usd','seed','date']
    a=d[d.policy.eq('Timing-aware ABC')];c=d[d.policy.eq('ABC-spend-capped optimiser')]
    paired=c.merge(a,on=join,suffixes=('_capped','_abc'),validate='one_to_one')
    assert len(paired)==960
    assert np.all(paired.total_spend_usd_capped<=paired.total_spend_usd_abc+.01)
    assert np.allclose(paired.allowed_spend_usd_capped,paired.total_spend_usd_abc)
    for context,g in t.groupby(keys):
        mask=np.ones(len(runs),dtype=bool)
        for key,value in zip(keys,context):mask&=runs[key].eq(value)
        row=runs[mask].iloc[0]
        assert np.isclose(row.fill_rate_pct,100*g.served.sum()/g.demand.sum())
        assert np.isclose(row.total_spend_usd,g.total_spend_usd.sum())
        assert np.isclose(row.loss_proxy_usd,g.holding_proxy_usd.sum()+g.lost_margin_proxy_usd.sum()+g.order_cost_usd.sum())
    cal=pd.read_csv(R/'calibration_detail.csv')
    assert len(cal[cal.split.eq('test')])==2*32*71
    assert len(cal[cal.split.eq('validation')])==2*17*71
    solver=runs[runs.policy.str.contains('optimiser')]
    text=f'''VERSION 3 SAVED-RESULT AUDIT — 4 DECEMBER 2026
PASS: 96 unique policy/scenario/seed runs.
PASS: 3,840 weekly decisions and 21,504 scored daily observations.
PASS: All total purchasing outlays respect their weekly cash limits.
PASS: Order-line fees reconcile to line count and are included in purchasing outlay.
PASS: All 960 capped-optimiser decisions respect matching ABC actual weekly outlay.
PASS: Nonnegative inventory and demand = served + unmet for every recorded day.
PASS: Every reported fill, purchasing outlay and loss proxy reconciles to daily traces.
PASS: Calibration includes 17 validation weeks and 32 evaluation weeks for 71 SKUs.
Solver retries: {int(solver.solver_retries.sum())}; retained nonzero statuses: {int(solver.solver_limits.sum())}.
Worst retained relative MIP gap: {solver.max_solver_gap.max():.4%}.
Unit tests are run separately with python -m unittest discover -p "test*.py" -v.
These checks establish model/result consistency, not business validity or realised savings.
'''
    (ROOT/'VERIFICATION_V3.txt').write_text(text,encoding='utf-8');print(text)

if __name__=='__main__':main()
