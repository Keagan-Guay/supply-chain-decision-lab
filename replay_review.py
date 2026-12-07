"""Replay reviewed quantities with subsequent historical orders held fixed.
python replay_review.py --demo
python replay_review.py --review path/to/completed_review.csv
No orders are sent. Demo decisions are hypothetical, never human approvals.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json
import numpy as np
import pandas as pd
import run_project as previous
from core import fulfil
from timed_planning import check_order
from review_orders import validate_review

ROOT=Path(__file__).resolve().parent

def replay(items,y,weeks,pools,initial,orders,ceilings,seed,delay,fee,config,
           planner=None,replan_after=None,decision_log=None):
    costs=items.BuyPrice.to_numpy(float);margin=np.maximum(items.SellPrice.to_numpy()-costs,0)
    stock=initial.copy();pipeline=[];rows=[];cutoff=pd.Timestamp(config['evaluation_start'])
    expected_dates={str(w['date'].date()) for w in weeks}
    if set(orders)!=expected_dates or set(ceilings)!=expected_dates:
        raise ValueError('Order schedule or ceilings do not cover exactly the simulation weeks')
    for k,w in enumerate(weeks):
        rng=np.random.default_rng(seed*10000+k)
        leads=np.array([max(1,int(np.ceil(rng.choice(p))))+delay for p in pools])
        for offset in range(7):
            day=w['date']+pd.Timedelta(days=offset)
            if day>pd.Timestamp(config['evaluation_end']):break
            due=np.zeros(len(items));pending=[]
            for arrival,j,qty,placed in pipeline:
                if arrival<=day:due[j]+=qty
                else:pending.append((arrival,j,qty,placed))
            pipeline=pending;opening=stock.copy();stock+=due
            q=np.zeros(len(items));outlay=0.
            if offset==0:
                key=str(day.date());q=np.asarray(orders[key],float)
                if planner is not None and day>pd.Timestamp(replan_after):
                    # Expose order age and quantity only. Never leak realised arrival dates.
                    visible=[(j,qty,placed) for _,j,qty,placed in pipeline]
                    q=np.asarray(planner(w,stock.copy(),visible,ceilings[key]),float)
                if q.shape!=(len(items),) or not np.isfinite(q).all():raise ValueError('Invalid order vector')
                outlay=check_order(q,costs,items.MOQ.to_numpy(),ceilings[key],fee)
                if decision_log is not None:
                    decision_log.extend(dict(date=key,sku=str(sku),quantity=int(q[j]),
                        line_outlay_usd=float(q[j]*costs[j]+fee*(q[j]>0)),weekly_ceiling_usd=float(ceilings[key]))
                        for j,sku in enumerate(items.index))
                for j in np.flatnonzero(q):pipeline.append((day+pd.Timedelta(days=int(leads[j])),j,q[j],day))
            demand=y[w['t']+offset];stock,served,lost=fulfil(stock,demand)
            if not np.allclose(opening+due-served,stock):raise ValueError('Inventory flow does not reconcile')
            if day>=cutoff:
                rows.append(dict(date=str(day.date()),demand_units=float(demand.sum()),served_units=float(served.sum()),
                    lost_units=float(lost.sum()),inventory_usd=float(stock@costs),outlay_usd=outlay,
                    holding_proxy_usd=float(stock@costs)*config['annual_holding_rate']/365,
                    lost_margin_proxy_usd=float(lost@margin),order_cost_usd=float(fee*np.count_nonzero(q))))
    trace=pd.DataFrame(rows)
    metric=dict(fill_rate_pct=100*trace.served_units.sum()/trace.demand_units.sum(),
        total_spend_usd=trace.outlay_usd.sum(),average_inventory_usd=trace.inventory_usd.mean(),
        loss_proxy_usd=trace[['holding_proxy_usd','lost_margin_proxy_usd','order_cost_usd']].sum().sum(),
        lost_units=trace.lost_units.sum(),ending_on_hand_usd=float(stock@costs),
        ending_pipeline_usd=float(sum(q*costs[j] for _,j,q,_ in pipeline)))
    return metric,trace

def schedules(decisions,items):
    ids=[str(x) for x in items.index];orders={};ceilings={}
    if decisions.duplicated(['date','sku']).any():raise ValueError('Duplicate SKU/date')
    for date,group in decisions.groupby('date'):
        if set(group.sku)!=set(ids):raise ValueError('Missing or extra SKU in schedule')
        group=group.set_index('sku').loc[ids]
        if group.weekly_spend_ceiling_usd.nunique()!=1:raise ValueError('Mixed weekly ceilings')
        orders[date]=group.recommended_units.to_numpy(float)
        ceilings[date]=float(group.weekly_spend_ceiling_usd.iloc[0])
    return orders,ceilings

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--demo',action='store_true');action.add_argument('--review',type=Path)
    parser.add_argument('--run',type=Path,help='Diagnostic run directory; defaults to latest')
    args=parser.parse_args()
    source=args.run or ROOT/'decision_runs'/json.loads((ROOT/'decision_runs/latest.json').read_text())['run_id']
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out=ROOT/'review_replays'/stamp;out.mkdir(parents=True)
    manifest={'status':'running','source_run':source.name,'mode':'hypothetical demo' if args.demo else 'reviewed input',
        'method':'Fixed future order schedule, identical demand and lead-time draws; no adaptive replanning',
        'business_impact_measured':False,'code_sha256':{},'input_sha256':{}}
    for name in ['replay_review.py','review_orders.py','core.py','timed_planning.py','run_project.py','config.json']:
        manifest['code_sha256'][name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    paths=[source/'sku_decisions.csv',source/'planner_review_queue.csv',source/'run_metrics.csv']
    paths+=list((ROOT/'data').glob('*.tsv'))
    if args.review:paths.append(args.review)
    for p in paths:manifest['input_sha256'][str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    def save(): (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    save()
    try:
        queue=pd.read_csv(source/'planner_review_queue.csv',dtype={'sku':str})
        config=json.loads((ROOT/'config.json').read_text());previous.OUT=out
        _,items,_,_,_,y,weeks,pools,initial,budget,_,_,_=previous.prepare(config)
        context=queue.iloc[0];config['base_budget']=budget
        d=pd.read_csv(source/'sku_decisions.csv',dtype={'sku':str})
        for col in ['policy','budget_multiplier','seed','delay_days','line_fee_usd']:
            d=d[d[col].eq(context[col])]
        orders,ceilings=schedules(d,items)
        if args.demo:
            # Select from information available at the decision time, not realised losses.
            reviewed=queue.copy();reviewed['review_status']='Approve'
            reviewed['approved_units']=reviewed.recommended_units
            reviewed['review_reason']='Hypothetical demo: retain original quantity'
            reviewed['reviewer']='AUTOMATED DEMO - NOT HUMAN APPROVAL'
            reviewed['reviewed_at_utc']=datetime.now(timezone.utc).isoformat()
            largest=reviewed.line_outlay_usd.idxmax()
            if reviewed.loc[largest,'recommended_units']<=0:raise ValueError('No positive order for demo')
            reviewed.loc[largest,['review_status','approved_units','review_reason']]=[
                'Reject',0,'Hypothetical demo: cancel largest cash-outlay line; not a recommended policy']
            reviewed.to_csv(out/'HYPOTHETICAL_demo_review.csv',index=False)
        else:reviewed=pd.read_csv(args.review,dtype={'sku':str})
        approved=validate_review(queue,reviewed)
        modified={k:v.copy() for k,v in orders.items()}
        date=str(context.date)
        modified[date]=approved.set_index('sku').loc[[str(i) for i in items.index],'approved_units'].to_numpy(float)
        common=(items,y,weeks,pools,initial)
        tail=(ceilings,int(context.seed),int(context.delay_days),float(context.line_fee_usd),config)
        base,bt=replay(*common,orders,*tail);changed,ct=replay(*common,modified,*tail)
        archived=pd.read_csv(source/'run_metrics.csv')
        for col in ['policy','budget_multiplier','seed','delay_days','line_fee_usd']:archived=archived[archived[col].eq(context[col])]
        if len(archived)!=1:raise ValueError('Ambiguous source metrics')
        for key,value in base.items():
            if not np.isclose(value,float(archived.iloc[0][key]),rtol=1e-10,atol=1e-6):
                raise ValueError(f'Baseline replay mismatch: {key}')
        comparison=pd.DataFrame([dict(metric=k,original=base[k],reviewed=changed[k],delta=changed[k]-base[k]) for k in base])
        comparison.to_csv(out/'impact_comparison.csv',index=False)
        approved.to_csv(out/'validated_review.csv',index=False)
        bt.to_csv(out/'baseline_daily.csv',index=False);ct.to_csv(out/'reviewed_daily.csv',index=False)
        manifest.update(status='passed',baseline_reconciliation='All seven metrics matched archived run within tight tolerance',
            output_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.csv')})
        save();(ROOT/'review_replays/latest.json').write_text(json.dumps({'run_id':stamp,'directory':str(out)},indent=2))
        print(comparison.to_string(index=False));print('SUCCESS',out)
    except Exception as exc:
        manifest.update(status='failed',error=str(exc));save();raise

if __name__=='__main__':main()
