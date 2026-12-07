"""Run six pre-specified cancellation cases; no outcome-based case selection."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib
import numpy as np
import pandas as pd
import run_project as previous
from adaptive_review import AdaptivePlanner
from replay_review import replay,schedules
from core import lead_pools
from timed_planning import block_paths

ROOT=Path(__file__).resolve().parent

def main():
    protocol=json.loads((ROOT/'stress_protocol.json').read_text())
    source=ROOT/'decision_runs'/json.loads((ROOT/'decision_runs/latest.json').read_text())['run_id']
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out=ROOT/'stress_runs'/stamp;out.mkdir(parents=True)
    manifest=dict(status='running',protocol=protocol,source_run=source.name,business_impact_measured=False)
    manifest['code_sha256']={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
        ['stress_review.py','adaptive_review.py','replay_review.py','core.py','run_project.py','timed_planning.py','config.json','stress_protocol.json']}
    inputs=[source/'sku_decisions.csv',source/'run_metrics.csv']+list((ROOT/'data').glob('*.tsv'))
    manifest['input_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    def save(): (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    save()
    try:
        config=json.loads((ROOT/'config.json').read_text());previous.OUT=out
        _,items,_,po,_,y,weeks,pools,initial,budget,_,_,_=previous.prepare(config)
        for k,w in enumerate(weeks):
            w['pools'],_=lead_pools(po,items,w['date'])
            w['paths'],w['leads']=block_paths(y[:w['t']],w['rate'],w['pools'],2026+k,24)
        source_decisions=pd.read_csv(source/'sku_decisions.csv',dtype={'sku':str})
        rows=[];all_metrics=[];all_solver=[]
        for b in protocol['budget_multipliers']:
            d=source_decisions[source_decisions.policy.eq('ABC-spend-capped optimiser') & source_decisions.budget_multiplier.eq(b)
                & source_decisions.seed.eq(protocol['seed']) & source_decisions.delay_days.eq(protocol['delay_days'])
                & source_decisions.line_fee_usd.eq(protocol['line_fee_usd'])]
            orders,ceilings=schedules(d,items)
            planner=AdaptivePlanner(items,protocol['line_fee_usd'],config['annual_holding_rate'])
            for date in protocol['dates']:
                basket=d[d.date.eq(date)].sort_values(['line_outlay_usd','sku'],ascending=[False,True])
                if basket.empty or basket.iloc[0].recommended_units<=0:raise ValueError('Case has no positive order')
                selected=basket.iloc[0];ids=[str(x) for x in items.index];j=ids.index(selected.sku)
                changed={k:v.copy() for k,v in orders.items()};changed[date][j]=0
                results={};traces={};before=len(planner.audit)
                for label,schedule,adaptive in [('fixed_original',orders,False),('fixed_changed',changed,False),
                    ('adaptive_original',orders,True),('adaptive_changed',changed,True)]:
                    m,t=replay(items,y,weeks,pools,initial,schedule,ceilings,protocol['seed'],protocol['delay_days'],
                        protocol['line_fee_usd'],config,planner=planner if adaptive else None,replan_after=date)
                    results[label]=m;traces[label]=t
                    all_metrics.append(dict(date=date,budget_multiplier=b,branch=label,**m))
                for label,t in traces.items():
                    pd.testing.assert_frame_equal(traces['fixed_original'].query('date < @date').reset_index(drop=True),
                        t.query('date < @date').reset_index(drop=True))
                # Confirm fixed original remains the known source schedule.
                archived=pd.read_csv(source/'run_metrics.csv')
                archived=archived[archived.policy.eq('ABC-spend-capped optimiser') & archived.budget_multiplier.eq(b)
                    & archived.seed.eq(protocol['seed'])].iloc[0]
                for key,value in results['fixed_original'].items():
                    if not np.isclose(value,archived[key],rtol=1e-10,atol=1e-6):raise ValueError('Baseline mismatch')
                row=dict(date=date,budget_multiplier=b,cancelled_sku=selected.sku,cancelled_units=int(selected.recommended_units),
                    cancelled_cash_usd=float(selected.line_outlay_usd))
                for key in ['lost_units','loss_proxy_usd','total_spend_usd','average_inventory_usd','fill_rate_pct']:
                    for mode in ['fixed','adaptive']:
                        row[f'{mode}_delta_{key}']=results[f'{mode}_changed'][key]-results[f'{mode}_original'][key]
                row['unmet_units_recovered_by_replanning']=row['fixed_delta_lost_units']-row['adaptive_delta_lost_units']
                rows.append(row)
                all_solver.extend(dict(r,case_date=date,budget_multiplier=b) for r in planner.audit[before:])
                pd.DataFrame(rows).to_csv(out/'case_results.csv',index=False)
                print(f'Completed budget={b} date={date} recovered={row["unmet_units_recovered_by_replanning"]:.0f}',flush=True)
        pd.DataFrame(all_metrics).to_csv(out/'branch_metrics.csv',index=False)
        pd.DataFrame(all_solver).to_csv(out/'solver_audit.csv',index=False)
        manifest.update(status='passed',cases=len(rows),output_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.csv')})
        save();(ROOT/'stress_runs/latest.json').write_text(json.dumps({'run_id':stamp,'directory':str(out)},indent=2))
        print('SUCCESS',out)
    except Exception as exc:
        manifest.update(status='failed',error=str(exc));save();raise

if __name__=='__main__':main()
