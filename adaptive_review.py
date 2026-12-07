"""Compare fixed and adaptively replanned outcomes of a validated review.
python adaptive_review.py
Uses the latest successful review replay, including explicitly labelled demos.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json
import numpy as np
import pandas as pd
import run_project as previous
from core import lead_pools
from timed_planning import block_paths,expected_inbound,recoverable_shortages,optimise_costed
from replay_review import replay,schedules
from review_orders import validate_review

ROOT=Path(__file__).resolve().parent

class AdaptivePlanner:
    """Reuse a solved basket only for an identical decision-time state.
    The same instance compares original/changed paths to avoid solver drift
    where their states are identical. Future receipts are never inputs.
    """
    def __init__(self,items,fee,holding):
        self.cost=items.BuyPrice.to_numpy(float)
        self.margin=np.maximum(items.SellPrice.to_numpy()-self.cost,0)
        self.moq=items.MOQ.to_numpy(int);self.fee=fee;self.holding=holding
        self.cache={};self.audit=[]
    def __call__(self,w,stock,pending,ceiling):
        key=(str(w['date']),tuple(stock),tuple(sorted((int(j),float(q),str(day)) for j,q,day in pending)),float(ceiling))
        if key in self.cache:
            q,status=self.cache[key];cached=True
        else:
            schedule,_=expected_inbound(pending,w['date'],w['pools'])
            shortage,_=recoverable_shortages(w['paths'],stock,schedule,w['leads'])
            q,status=optimise_costed(shortage,self.cost,self.margin,self.moq,ceiling,self.fee,self.holding)
            self.cache[key]=(q.copy(),status);cached=False
        self.audit.append(dict(date=str(w['date'].date()),cached=cached,**status))
        return q.copy()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',type=Path,help='Review replay folder; defaults to latest')
    args=parser.parse_args()
    reviewed_run=args.replay or ROOT/'review_replays'/json.loads((ROOT/'review_replays/latest.json').read_text())['run_id']
    prior=json.loads((reviewed_run/'manifest.json').read_text())
    if prior['status']!='passed':raise ValueError('Review replay must have passed')
    # Verify saved review inputs before reusing them.
    for name,expected in prior['output_sha256'].items():
        if hashlib.sha256((reviewed_run/name).read_bytes()).hexdigest()!=expected:raise ValueError('Modified replay output: '+name)
    source=ROOT/'decision_runs'/prior['source_run']
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out=ROOT/'adaptive_runs'/stamp;out.mkdir(parents=True)
    manifest=dict(status='running',review_run=reviewed_run.name,source_run=source.name,mode=prior['mode'],
        business_impact_measured=False,comparison='Paired original/reviewed schedules; replan after review week in both branches')
    manifest['code_sha256']={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
        ['adaptive_review.py','replay_review.py','review_orders.py','timed_planning.py','core.py','run_project.py','config.json']}
    inputs=[source/'sku_decisions.csv',source/'planner_review_queue.csv',reviewed_run/'validated_review.csv',
        reviewed_run/'impact_comparison.csv']+list((ROOT/'data').glob('*.tsv'))
    manifest['input_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    def save(): (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    save()
    try:
        config=json.loads((ROOT/'config.json').read_text());previous.OUT=out
        _,items,_,po,_,y,weeks,pools,initial,budget,_,_,_=previous.prepare(config)
        queue=pd.read_csv(source/'planner_review_queue.csv',dtype={'sku':str})
        reviewed=pd.read_csv(reviewed_run/'validated_review.csv',dtype={'sku':str})
        approved=validate_review(queue,reviewed);context=queue.iloc[0];date=str(context.date)
        d=pd.read_csv(source/'sku_decisions.csv',dtype={'sku':str})
        for col in ['policy','budget_multiplier','seed','delay_days','line_fee_usd']:d=d[d[col].eq(context[col])]
        orders,ceilings=schedules(d,items)
        modified={k:v.copy() for k,v in orders.items()}
        modified[date]=approved.set_index('sku').loc[[str(i) for i in items.index],'approved_units'].to_numpy(float)
        for k,w in enumerate(weeks):
            current,_=lead_pools(po,items,w['date']);w['pools']=current
            w['paths'],w['leads']=block_paths(y[:w['t']],w['rate'],current,2026+k,24)
        planner=AdaptivePlanner(items,float(context.line_fee_usd),config['annual_holding_rate'])
        common=(items,y,weeks,pools,initial);tail=(ceilings,int(context.seed),int(context.delay_days),float(context.line_fee_usd),config)
        results={};traces={};decisions={}
        for label,schedule,adaptive in [('Original fixed',orders,False),('Reviewed fixed',modified,False),
            ('Original replanned',orders,True),('Reviewed replanned',modified,True)]:
            logs=[];before=len(planner.audit)
            metrics,trace=replay(*common,schedule,*tail,planner=planner if adaptive else None,replan_after=date,decision_log=logs)
            results[label]=metrics;traces[label]=trace;decisions[label]=pd.DataFrame(logs)
            for row in planner.audit[before:]:row['branch']=label
            print('Completed',label,flush=True)
        # Preserve identical history before the intervention, including in adaptive branches.
        for label,trace in traces.items():
            pd.testing.assert_frame_equal(traces['Original fixed'].loc[traces['Original fixed'].date<date].reset_index(drop=True),
                trace.loc[trace.date<date].reset_index(drop=True))
        fixed=pd.read_csv(reviewed_run/'impact_comparison.csv').set_index('metric')
        for key in results['Original fixed']:
            for label,col in [('Original fixed','original'),('Reviewed fixed','reviewed')]:
                if not np.isclose(results[label][key],fixed.loc[key,col],rtol=1e-10,atol=1e-6):raise ValueError('Fixed replay changed')
        table=pd.DataFrame(results).rename_axis('metric').reset_index()
        table['review_effect_fixed']=table['Reviewed fixed']-table['Original fixed']
        table['review_effect_replanned']=table['Reviewed replanned']-table['Original replanned']
        table.to_csv(out/'adaptive_impact.csv',index=False)
        pd.concat([t.assign(branch=label) for label,t in traces.items()]).to_csv(out/'daily_outcomes.csv',index=False)
        pd.concat([t.assign(branch=label) for label,t in decisions.items()]).to_csv(out/'order_schedule.csv',index=False)
        pd.DataFrame(planner.audit).to_csv(out/'solver_audit.csv',index=False)
        manifest.update(status='passed',checks='Fixed results reconciled; pre-intervention history matched; all weekly orders checked for cash/MOQ',
            output_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.csv')})
        save();(ROOT/'adaptive_runs/latest.json').write_text(json.dumps({'run_id':stamp,'directory':str(out)},indent=2))
        print(table.to_string(index=False));print('SUCCESS',out)
    except Exception as exc:
        manifest.update(status='failed',error=str(exc));save();raise

if __name__=='__main__':main()
