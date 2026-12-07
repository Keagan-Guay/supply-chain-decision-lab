"""Audited diagnostic replay: python run_decision_pipeline.py.
Keeps published V3 results intact. No purchase orders are sent.
"""
from pathlib import Path
import hashlib,json,sys,traceback
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import run_project as previous
from core import lead_pools
from timed_planning import block_paths
from run_v3 import run_one

ROOT=Path(__file__).resolve().parent

def main():
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out=ROOT/'decision_runs'/stamp;out.mkdir(parents=True)
    manifest={'run_id':stamp,'status':'running','scope':'Diagnostic replay: budgets 70% and 100%, delay 0, fee USD25, seed 11',
        'business_impact_measured':False,'files':{},'code_sha256':{}}
    for name in ['run_decision_pipeline.py','run_v3.py','timed_planning.py','core.py','run_project.py','config.json']:
        manifest['code_sha256'][name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    manifest['input_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'data').glob('*') if p.is_file()}
    status=out/'manifest.json'
    status.write_text(json.dumps(manifest,indent=2))
    try:
        config=json.loads((ROOT/'config.json').read_text());previous.OUT=out
        _,items,_,po,dates,y,weeks,pools,initial,budget,method,_,_=previous.prepare(config)
        config['base_budget']=budget
        for k,w in enumerate(weeks):
            current,_=lead_pools(po,items,w['date']);w['pools']=current
            w['paths'],w['leads']=block_paths(y[:w['t']],w['rate'],current,2026+k,24)
        all_decisions=[];all_sku=[];metrics=[]
        for b in [.7,1.]:
            caps=None
            for policy in ['Timing-aware ABC','ABC-spend-capped optimiser']:
                r=run_one(items,y,weeks,pools,initial,budget*b,0,11,25,policy,config,caps,audit=True)
                if caps is None:caps={d['date']:d['total_spend_usd'] for d in r['decisions']}
                context={'policy':policy,'budget_multiplier':b,'seed':11,'delay_days':0,'line_fee_usd':25}
                d=pd.DataFrame(r['sku_decisions']);s=pd.DataFrame(r['sku_outcomes']);m=r['metric']
                # Reconcile both SKU explanations and realised outcomes with the simulator.
                for row in r['decisions']:
                    assert np.isclose(d.loc[d.date.eq(row['date']),'line_outlay_usd'].sum(),row['total_spend_usd'])
                for actual,expected in [(s.outlay_usd.sum(),m['total_spend_usd']),
                    (s.lost_margin_proxy_usd.sum()+s.holding_proxy_usd.sum()+s.order_cost_usd.sum(),m['loss_proxy_usd']),
                    (100*s.served_units.sum()/s.demand_units.sum(),m['fill_rate_pct'])]:assert np.isclose(actual,expected)
                s=s.groupby('sku',as_index=False).agg(demand_units=('demand_units','sum'),served_units=('served_units','sum'),
                    lost_units=('lost_units','sum'),average_inventory_usd=('inventory_usd','mean'),
                    lost_margin_proxy_usd=('lost_margin_proxy_usd','sum'),holding_proxy_usd=('holding_proxy_usd','sum'),
                    order_cost_usd=('order_cost_usd','sum'),outlay_usd=('outlay_usd','sum'))
                all_decisions.append(d.assign(**context));all_sku.append(s.assign(**context));metrics.append(m)
                print(f'Completed and reconciled {b} {policy}',flush=True)
        decisions=pd.concat(all_decisions,ignore_index=True);sku=pd.concat(all_sku,ignore_index=True)
        decisions.to_csv(out/'sku_decisions.csv',index=False);sku.to_csv(out/'sku_outcomes.csv',index=False)
        pd.DataFrame(metrics).to_csv(out/'run_metrics.csv',index=False)
        baseline=sku[sku.policy.eq('Timing-aware ABC')]
        paired=sku[sku.policy.eq('ABC-spend-capped optimiser')].merge(baseline,on=['sku','budget_multiplier','seed','delay_days','line_fee_usd'],suffixes=('','_abc'),validate='one_to_one')
        for col in ['lost_units','lost_margin_proxy_usd','holding_proxy_usd','order_cost_usd','average_inventory_usd','outlay_usd']:
            paired['delta_'+col]=paired[col]-paired[col+'_abc']
        paired['delta_loss_proxy_usd']=paired.delta_lost_margin_proxy_usd+paired.delta_holding_proxy_usd+paired.delta_order_cost_usd
        paired.sort_values('delta_loss_proxy_usd',ascending=False).to_csv(out/'sku_economic_diagnosis.csv',index=False)
        # A review template for one historical decision, never mixed across policies/weeks.
        queue=decisions[decisions.policy.eq('ABC-spend-capped optimiser') & decisions.budget_multiplier.eq(.7)
            & decisions.date.eq(config['evaluation_start'])].copy()
        queue['review_status']='Pending';queue['approved_units']='';queue['review_reason']=''
        queue['reviewer']='';queue['reviewed_at_utc']=''
        queue.to_csv(out/'planner_review_queue.csv',index=False)
        for p in out.glob('*.csv'):manifest['files'][p.name]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'rows':len(pd.read_csv(p))}
        manifest.update(status='passed',reconciliation='SKU costs, loss proxy, fill rate and weekly purchasing totals reconciled')
        status.write_text(json.dumps(manifest,indent=2))
        (ROOT/'decision_runs'/'latest.json').write_text(json.dumps({'run_id':stamp,'directory':str(out)},indent=2))
        print('SUCCESS',out,flush=True)
    except Exception:
        manifest.update(status='failed',error=traceback.format_exc());status.write_text(json.dumps(manifest,indent=2));raise

if __name__=='__main__':main()
