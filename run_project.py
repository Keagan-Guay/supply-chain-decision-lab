"""Reproduce the entire Lokad study: python run_project.py

Outputs are evidence files, not live purchase orders. See METHODOLOGY.txt.
"""
from pathlib import Path
import json,time
import numpy as np
import pandas as pd
from core import (load_data,forecast,lead_pools,demand_samples,greedy_orders,
                  optimise_orders,validate_order,fulfil,METHODS)
from download_data import manifest

ROOT=Path(__file__).parent
OUT=ROOT/'results'
POLICIES=['ABC order-up-to','Risk-priority','Stochastic optimiser']

def prepare(config):
    items,sales,po,bom,audit=load_data(ROOT/'data')
    start=pd.Timestamp(config['simulation_start'])
    prior=sales[sales.Date<start]
    first=prior.groupby('Id').Date.min()
    active=prior[prior.Date>=start-pd.Timedelta(days=180)].groupby('Id').Quantity.sum()
    ids=[i for i in items.index if i in first.index and first[i]<=start-pd.Timedelta(days=182)
         and active.get(i,0)>0 and pd.notna(items.loc[i,'Supplier']) and pd.notna(items.loc[i,'MOQ'])]
    chosen_items=items.loc[ids].copy()
    n=len(ids)
    dates=pd.date_range(sales.Date.min(),sales.Date.max())
    daily=sales.groupby(['Date','Id']).Quantity.sum().unstack(fill_value=0).reindex(index=dates,columns=ids,fill_value=0).fillna(0)
    y=daily.to_numpy(float)
    validation=pd.date_range(config['validation_start'],config['validation_end'],freq='W-MON',inclusive='left')
    test=pd.date_range(config['evaluation_start'],config['evaluation_end'],freq='W-MON')
    scores=[]
    for split,origins in [('validation',validation),('test',test)]:
        for method in METHODS:
            error,bias,units=0.,0.,0.
            for day in origins:
                t=dates.get_loc(day)
                pred=forecast(y[:t],method)*7
                actual=y[t:t+7].sum(axis=0)
                error+=np.abs(pred-actual).sum();bias+=(pred-actual).sum();units+=actual.sum()
            scores.append({'split':split,'method':method,'wape_pct':error/units*100,'bias_pct':bias/units*100,'weeks':len(origins)})
    scores=pd.DataFrame(scores)
    method=config.get('forced_forecast') or scores[scores.split.eq('validation')].sort_values('wape_pct').iloc[0].method
    scores['chosen_on_validation']=scores.method.eq(method)
    scores.to_csv(OUT/'forecast_benchmarks.csv',index=False)
    training_y=y[:dates.get_loc(start)]
    value=training_y[-182:].sum(axis=0)*chosen_items.SellPrice.to_numpy()
    rank=np.argsort(-value)
    share_before=(np.cumsum(value[rank])-value[rank])/value.sum()
    abc=np.empty(n,dtype=object);abc[rank]=np.where(share_before<.8,'A',np.where(share_before<.95,'B','C'))
    # XYZ is descriptive; demand scenarios carry uncertainty into all policies.
    weekly=training_y[-182:].reshape(26,7,n).sum(axis=1)
    cv=weekly.std(axis=0,ddof=1)/np.maximum(weekly.mean(axis=0),1e-9)
    chosen_items['ABC']=abc;chosen_items['XYZ']=np.where(cv<=.5,'X',np.where(cv<=1,'Y','Z'))
    chosen_items['training_sales_value_usd']=value
    chosen_items.to_csv(OUT/'assortment.csv',index_label='sku')
    audit.loc[len(audit)]=['Frozen simulation assortment',n,'Known >=182 days before simulation and active in prior 180 days']
    audit.loc[len(audit)]=['Excluded catalogue items',len(items)-n,'New, inactive, bundle or missing supplier/MOQ; not dropped based on future outcomes']
    audit.to_csv(OUT/'data_audit.csv',index=False)
    decision_dates=pd.date_range(start,config['evaluation_end'],freq='W-MON')
    weeks=[]
    for k,date in enumerate(decision_dates):
        t=dates.get_loc(date)
        rate=forecast(y[:t],method)
        pools,_=lead_pools(po,chosen_items,date)
        samples,horizons=demand_samples(y[:t],rate,pools,2026+k,config['bootstrap_samples'])
        weeks.append({'date':date,'t':t,'rate':rate,'samples':samples,'horizons':horizons})
    actual_pools,_=lead_pools(po,chosen_items,start)
    first_rate=weeks[0]['rate']
    initial=np.ceil(first_rate*(np.array([p.mean() for p in actual_pools])+7))
    base_budget=float(7*first_rate@chosen_items.BuyPrice.to_numpy())
    daily.to_csv(OUT/'daily_demand.csv',index_label='date')
    return items,chosen_items,sales,po,dates,y,weeks,actual_pools,initial,base_budget,method,scores,audit

def simulate(items,dates,y,weeks,pools,initial,budget,delay,seed,policy,config):
    costs=items.BuyPrice.to_numpy(float)
    margins=np.maximum(items.SellPrice.to_numpy()-costs,0)
    moq=items.MOQ.to_numpy(int)
    stock=initial.copy();pipeline=[]
    demand_sum=served_sum=lost_margin=holding=inventory_sum=spend=0.
    empty_days=days=order_count=0
    eval_start=pd.Timestamp(config['evaluation_start'])
    decisions=[];daily_rows=[];gap_values=[];limit_count=0
    traced=seed==config['seeds'][0] and delay==0 and abs(budget/config['base_budget']-1)<1e-8
    for k,w in enumerate(weeks):
        # Identical random lead realization for each SKU/week across policies.
        rng=np.random.default_rng(seed*10000+k)
        realised=np.array([max(1,int(np.ceil(rng.choice(p))))+delay for p in pools])
        for offset in range(7):
            date=w['date']+pd.Timedelta(days=offset)
            if date>pd.Timestamp(config['evaluation_end']):break
            due=np.zeros(len(items))
            remaining=[]
            for arrival,sku,quantity in pipeline:
                if arrival<=date:due[sku]+=quantity
                else:remaining.append((arrival,sku,quantity))
            pipeline=remaining
            opening=stock.copy();stock+=due
            q=np.zeros(len(items),dtype=int)
            if offset==0:
                inbound=np.zeros(len(items))
                for _,sku,quantity in pipeline:inbound[sku]+=quantity
                position=stock+inbound
                target=np.quantile(w['samples'],.95,axis=0)
                if policy=='ABC order-up-to':
                    priority=np.argsort(-items.training_sales_value_usd.to_numpy())
                    q=greedy_orders(target,position,costs,moq,budget,priority)
                elif policy=='Risk-priority':
                    risk=(w['samples']>position[None,:]).mean(axis=0)*margins/costs
                    q=greedy_orders(target,position,costs,moq,budget,np.argsort(-risk))
                else:
                    q,status=optimise_orders(w['samples'],position,costs,margins,moq,budget,
                        w['horizons'],config['annual_holding_rate'])
                    gap_values.append(status['gap']);limit_count+=status['status']!=0
                validate_order(q,costs,moq,budget)
                for j in np.flatnonzero(q):
                    pipeline.append((date+pd.Timedelta(days=int(realised[j])),j,q[j]))
                if date>=eval_start:
                    spend+=float(q@costs);order_count+=int((q>0).sum())
                decisions.append({'date':str(date.date()),'policy':policy,'budget_usd':budget,
                    'spend_usd':float(q@costs),'ordered_units':int(q.sum()),'seed':seed,'delay_days':delay})
            demand=y[w['t']+offset]
            stock,shipped,lost=fulfil(stock,demand)
            assert np.allclose(opening+due-shipped,stock)
            if date>=eval_start:
                demand_sum+=demand.sum();served_sum+=shipped.sum()
                lost_margin+=float(lost@margins)
                inventory_sum+=float(stock@costs)
                holding+=float(stock@costs)*config['annual_holding_rate']/365
                empty_days+=int(((lost>0)&(demand>0)).sum());days+=1
                if traced:
                    daily_rows.append({'date':str(date.date()),'policy':policy,'requested_units':float(demand.sum()),
                        'fulfilled_units':float(shipped.sum()),'lost_units':float(lost.sum()),
                        'on_hand_value_usd':float(stock@costs),'receipt_units':float(due.sum()),
                        'order_spend_usd':float(q@costs)})
    pipeline_value=sum(q*costs[j] for _,j,q in pipeline)
    metrics={'policy':policy,'seed':seed,'budget_multiplier':round(budget/config['base_budget'],2),
        'delay_days':delay,'fill_rate_pct':100*served_sum/demand_sum,'lost_units':demand_sum-served_sum,
        'average_inventory_usd':inventory_sum/days,'purchase_spend_usd':spend,
        'holding_cost_proxy_usd':holding,'lost_margin_proxy_usd':lost_margin,
        'economic_loss_proxy_usd':holding+lost_margin,'shortage_sku_days':empty_days,
        'ending_on_hand_usd':float(stock@costs),'ending_pipeline_usd':float(pipeline_value),
        'order_lines':order_count,'max_solver_gap':max(gap_values,default=0),
        'solver_limit_count':int(limit_count),'evaluation_days':days}
    return metrics,decisions,daily_rows

def snapshot_plan(all_items,sales,po,method,base_budget,config):
    asof=sales.Date.max()+pd.Timedelta(days=1)
    valid=all_items[all_items.Supplier.notna() & all_items.MOQ.notna() & all_items.StockOnOrder.ge(0)].copy()
    active=sales[sales.Date>=asof-pd.Timedelta(days=84)].groupby('Id').Quantity.sum()
    valid=valid.loc[valid.index.isin(active.index)]
    dates=pd.date_range(asof-pd.Timedelta(days=182),asof-pd.Timedelta(days=1))
    daily=sales.groupby(['Date','Id']).Quantity.sum().unstack(fill_value=0).reindex(index=dates,columns=valid.index,fill_value=0).fillna(0)
    pools,sources=lead_pools(po,valid,asof)
    rate=forecast(daily.to_numpy(float),method)
    samples,horizons=demand_samples(daily.to_numpy(float),rate,pools,991,config['bootstrap_samples'])
    position=(valid.StockOnHand+valid.StockOnOrder).to_numpy()
    costs=valid.BuyPrice.to_numpy();margins=np.maximum(valid.SellPrice.to_numpy()-costs,0)
    q,status=optimise_orders(samples,position,costs,margins,valid.MOQ.to_numpy(int),base_budget,horizons)
    valid['expected_weekly_units']=rate*7
    valid['lead_time_mean_days']=[p.mean() for p in pools]
    valid['lead_time_p90_days']=[np.quantile(p,.9) for p in pools]
    valid['lead_time_evidence']=sources
    valid['inventory_position']=position
    valid['coverage_risk_before']=(samples>position[None,:]).mean(axis=0)
    valid['coverage_risk_after']=(samples>(position+q)[None,:]).mean(axis=0)
    valid['coverage_risk_if_inbound_late']=(samples>(valid.StockOnHand.to_numpy()+q)[None,:]).mean(axis=0)
    valid['recommended_units']=q;valid['purchase_usd']=q*costs
    valid['expected_uncovered_units']=np.maximum(samples-position[None,:]-q[None,:],0).mean(axis=0)
    valid['review_action']=np.where(valid.StockOnOrder>0,'Confirm inbound due dates before approval',
        np.where(valid.expected_uncovered_units>0,'Review funding / supplier alternatives','Review and approve; no PO sent'))
    valid.sort_values('expected_uncovered_units',ascending=False).to_csv(OUT/'purchase_recommendations.csv',index_label='sku')
    invalid=all_items[all_items.StockOnOrder.lt(0)|all_items.Supplier.isna()|all_items.MOQ.isna()].copy()
    invalid['reason']=np.where(invalid.StockOnOrder.lt(0),'Invalid negative StockOnOrder','Bundle / missing supplier or MOQ')
    invalid.to_csv(OUT/'manual_review.csv',index_label='sku')
    received=po[(po.DeliveryDate<asof)&po.lead_days.ge(0)].copy()
    received=received.merge(all_items[['SupplierLeadTime']],left_on='Id',right_index=True)
    received['over_default']=received.lead_days>received.SupplierLeadTime
    supplier=received.groupby('Supplier').agg(receipt_lines=('Id','size'),mean_lead_days=('lead_days','mean'),
        p90_lead_days=('lead_days',lambda x: x.quantile(.9)),share_over_catalogue_lead=('over_default','mean'))
    supplier.to_csv(OUT/'supplier_scorecard.csv')
    return str(asof.date()),len(valid),status

def main():
    started=time.time();OUT.mkdir(exist_ok=True)
    config=json.loads((ROOT/'config.json').read_text())
    (ROOT/'data'/'manifest.json').write_text(json.dumps(manifest(ROOT/'data'),indent=2))
    all_items,items,sales,po,dates,y,weeks,pools,initial,budget,method,scores,audit=prepare(config)
    config['base_budget']=budget
    print(f'{len(items)} frozen SKUs; forecast {method}; weekly base budget ${budget:,.2f}',flush=True)
    metrics=[];decision_log=[];daily_log=[]
    for multiplier in config['budget_multipliers']:
        for delay in config['supplier_delay_days']:
            for seed in config['seeds']:
                for policy in POLICIES:
                    m,d,trace=simulate(items,dates,y,weeks,pools,initial,budget*multiplier,delay,seed,policy,config)
                    metrics.append(m);decision_log.extend(d);daily_log.extend(trace)
                print(f'Completed budget {multiplier}, delay {delay}, seed {seed}',flush=True)
    results=pd.DataFrame(metrics)
    results.to_csv(OUT/'simulation_runs.csv',index=False)
    numeric=[c for c in results.select_dtypes('number') if c not in ['seed','budget_multiplier','delay_days']]
    group=results.groupby(['budget_multiplier','delay_days','policy'])[numeric].mean().reset_index()
    group.to_csv(OUT/'scenario_summary.csv',index=False)
    pd.DataFrame(decision_log).to_csv(OUT/'decision_audit.csv',index=False)
    pd.DataFrame(daily_log).to_csv(OUT/'daily_trace.csv',index=False)
    asof,planning_skus,status=snapshot_plan(all_items,sales,po,method,budget,config)
    summary={'source':'Lokad 1-echelon 2017, fictitious retailer; archived original files',
        'catalogue_skus':len(all_items),'sales_lines':len(sales),'raw_sales_lines':138181,
        'purchase_order_lines':len(po),'simulation_skus':len(items),'snapshot_plan_skus':planning_skus,
        'forecast_chosen':method,'base_weekly_budget_usd':budget,'snapshot_asof_assumption':asof,
        'simulation_runs':len(results),'warmup_days':56,'evaluation_days':224,
        'runtime_seconds':round(time.time()-started,1),'config':config,
        'snapshot_solver':status,'source_is_synthetic':True,'real_business_impact_measured':False}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
