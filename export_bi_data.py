"""Publish tidy, reconciled BI source tables from the completed v3 study."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).parent
OUT=ROOT/'dashboard_data'

def main():
    OUT.mkdir(exist_ok=True)
    t=pd.read_csv(ROOT/'results_v3'/'daily_trace.csv',parse_dates=['date'])
    t['week_start']=t.date-pd.to_timedelta(t.date.dt.dayofweek,unit='D')
    keys=['policy','budget_multiplier','delay_days','line_fee_usd','week_start']
    # Aggregate seven days within each seed before averaging the three replications.
    weekly=t.groupby(keys+['seed']).agg(demand_units=('demand','sum'),served_units=('served','sum'),
        unmet_units=('lost','sum'),average_inventory_usd=('inventory_usd','mean'),
        goods_spend_usd=('goods_usd','sum'),order_cost_usd=('order_cost_usd','sum'),
        purchasing_outlay_usd=('total_spend_usd','sum'),order_lines=('order_lines','sum'),
        holding_cost_proxy_usd=('holding_proxy_usd','sum'),lost_margin_proxy_usd=('lost_margin_proxy_usd','sum')).reset_index()
    w=weekly.groupby(keys).mean(numeric_only=True).drop(columns='seed').reset_index()
    w['loss_proxy_usd']=w.holding_cost_proxy_usd+w.lost_margin_proxy_usd+w.order_cost_usd
    base=w[w.policy.eq('Timing-aware ABC')].drop(columns='policy')
    measures=[c for c in base if c not in keys]
    base=base.rename(columns={c:'abc_'+c for c in measures})
    w=w.merge(base,on=keys[1:],validate='many_to_one')
    w['scenario']=w.apply(lambda r:f"{r.budget_multiplier:.0%} budget / +{r.delay_days}d delay / ${r.line_fee_usd:g} line fee",axis=1)
    w['simulation_seeds']=3
    w['evidence_type']='Synthetic-data simulation'
    w['week_start']=w.week_start.dt.strftime('%Y-%m-%d')
    w=w[['scenario','policy','week_start']+[c for c in w if c not in ['scenario','policy','week_start']]]
    assert len(w)==1024 and not w.duplicated(['scenario','policy','week_start']).any()
    runs=pd.read_csv(ROOT/'results_v3'/'runs.csv')
    expected=runs.groupby(keys[:4]).mean(numeric_only=True)
    for context,g in w.groupby(keys[:4]):
        r=expected.loc[context]
        assert np.isclose(g.purchasing_outlay_usd.sum(),r.total_spend_usd)
        assert np.isclose(g.average_inventory_usd.mean(),r.average_inventory_usd)
        assert np.isclose(100*g.served_units.sum()/g.demand_units.sum(),r.fill_rate_pct)
        assert np.isclose(g.loss_proxy_usd.sum(),r.loss_proxy_usd)
    w.to_csv(OUT/'weekly_policy_metrics.csv',index=False)
    suppliers=pd.read_csv(ROOT/'results'/'supplier_scorecard.csv')
    suppliers['evidence_type']='Synthetic source purchase receipts'
    suppliers.to_csv(OUT/'supplier_metrics.csv',index=False)
    pd.read_csv(ROOT/'results_v3'/'calibration_summary.csv').to_csv(OUT/'forecast_calibration.csv',index=False)
    pd.read_csv(ROOT/'results_v3'/'data_audit.csv').to_csv(OUT/'data_quality.csv',index=False)
    base=w[(w.budget_multiplier.eq(1))&(w.delay_days.eq(0))&(w.line_fee_usd.eq(25))]
    control=base.groupby('policy').agg(served_units=('served_units','sum'),demand_units=('demand_units','sum'),
        purchasing_outlay_usd=('purchasing_outlay_usd','sum'),average_inventory_usd=('average_inventory_usd','mean'),
        loss_proxy_usd=('loss_proxy_usd','sum')).reset_index()
    control['fill_rate']=control.served_units/control.demand_units
    control.to_csv(OUT/'dashboard_control_totals.csv',index=False)
    print('Exported 1,024 weekly rows,',len(suppliers),'supplier rows, calibration and audit tables.')
    print('Reconciled all 32 policy/scenario combinations to simulation results.')

if __name__=='__main__':main()
