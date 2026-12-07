import sys
"""Timing/cost study. Run after downloading data: python run_v3.py
Resumable checkpoints are keyed by analysis code and configuration hashes.
"""
from pathlib import Path
import hashlib,json,time
import numpy as np
import pandas as pd
import run_project as previous
from core import forecast,lead_pools,fulfil
from timed_planning import block_paths,expected_inbound,recoverable_shortages,greedy_costed,optimise_costed,check_order

ROOT=Path(__file__).parent
OUT=ROOT/'results_v3'  # overridden by config['output_dir']
POLICIES=['Timing-aware ABC','Timing-aware risk','Timing-aware optimiser','ABC-spend-capped optimiser']

def run_one(items,y,weeks,pools,initial,budget,delay,seed,fee,policy,config,caps=None,audit=False):
    costs=items.BuyPrice.to_numpy();margin=np.maximum(items.SellPrice.to_numpy()-costs,0);moq=items.MOQ.to_numpy(int)
    priority=np.argsort(-items.training_sales_value_usd.to_numpy())
    stock=initial.copy();pipeline=[];logs=[];trace=[];gaps=[];retries=limits=0
    cutoff=pd.Timestamp(config['evaluation_start'])
    final=pd.Timestamp(config['evaluation_end'])
    sku_decisions=[];sku_outcomes=[]
    for k,w in enumerate(weeks):
        rng=np.random.default_rng(seed*10000+k)
        realised=np.array([max(1,int(np.ceil(rng.choice(p))))+delay for p in pools])
        for offset in range(7):
            day=w['date']+pd.Timedelta(days=offset)
            if day>final:break
            due=np.zeros(len(items));pending=[]
            for actual,sku,qty,placed in pipeline:
                if actual<=day:due[sku]+=qty
                else:pending.append((actual,sku,qty,placed))
            pipeline=pending;opening=stock.copy();stock+=due
            goods=ordering=total=0.;q=np.zeros(len(items),dtype=int)
            if offset==0:
                # Deliberately discard actual future receipt timestamps before planning.
                visible=[(sku,qty,placed) for _,sku,qty,placed in pipeline]
                schedule,overdue=expected_inbound(visible,day,w['pools'])
                shortage,unavoidable=recoverable_shortages(w['paths'],stock,schedule,w['leads'])
                limit=budget if caps is None else min(budget,caps[str(day.date())])
                target=np.quantile(shortage,.95,axis=0)
                if policy=='Timing-aware ABC':
                    q=greedy_costed(target,costs,moq,limit,priority,fee)
                elif policy=='Timing-aware risk':
                    risk=(shortage>0).mean(axis=0)*margin/(costs+fee/np.maximum(moq,1))
                    q=greedy_costed(target,costs,moq,limit,np.argsort(-risk),fee)
                else:
                    q,status=optimise_costed(shortage,costs,margin,moq,limit,fee,config['annual_holding_rate'])
                    gaps.append(status['gap']);retries+=status['retried'];limits+=status['status']!=0
                total=check_order(q,costs,moq,limit,fee)
                goods=float(q@costs);ordering=float(np.count_nonzero(q)*fee)
                if audit:
                    inbound=np.zeros(len(items))
                    for sku,qty,placed in visible:inbound[sku]+=qty
                    recovered=np.minimum(shortage,q[None,:]).mean(axis=0)
                    for j,sku in enumerate(items.index):
                        sku_decisions.append({'date':str(day.date()),'sku':str(sku),
                            'supplier':str(items.iloc[j].Supplier),'on_hand_units':float(stock[j]),
                            'inbound_units':float(inbound[j]),'inventory_position_units':float(stock[j]+inbound[j]),
                            'forecast_daily_units':float(w['rate'][j]),
                            'median_new_lead_days':float(np.median(w['leads'][:,j])),
                            'p90_new_lead_days':float(np.quantile(w['leads'][:,j],.9)),
                            'expected_recoverable_shortage_units':float(shortage[:,j].mean()),
                            'expected_unavoidable_shortage_units':float(unavoidable[:,j].mean()),
                            'recommended_units':int(q[j]),'moq':int(moq[j]),'unit_cost_usd':float(costs[j]),
                            'weekly_spend_ceiling_usd':float(limit),
                            'unit_margin_proxy_usd':float(margin[j]),
                            'line_outlay_usd':float(q[j]*costs[j]+fee*(q[j]>0)),
                            'expected_recovered_units':float(recovered[j]),
                            'expected_recovered_margin_proxy_usd':float(recovered[j]*margin[j]),
                            'decision_note':('Selected by '+policy if q[j]>0 else
                                'No modelled recoverable shortage' if target[j]<=0 else
                                'Not selected under joint budget, MOQ and policy objective'),
                            'evidence_type':'Synthetic simulation; model estimate, not causal explanation'})
                for j in np.flatnonzero(q):pipeline.append((day+pd.Timedelta(days=int(realised[j])),j,int(q[j]),day))
                logs.append({'date':str(day.date()),'allowed_spend_usd':limit,'goods_usd':goods,
                    'order_cost_usd':ordering,'total_spend_usd':total,'order_lines':int(np.count_nonzero(q)),
                    'expected_unavoidable_units':float(unavoidable.mean(axis=0).sum()),'overdue_inbound_units':float(overdue)})
            demand=y[w['t']+offset]
            stock,shipped,lost=fulfil(stock,demand)
            assert np.allclose(opening+due-shipped,stock)
            if day>=cutoff:
                if audit:
                    for j,sku in enumerate(items.index):
                        sku_outcomes.append({'date':str(day.date()),'sku':str(sku),
                            'demand_units':float(demand[j]),'served_units':float(shipped[j]),
                            'lost_units':float(lost[j]),'inventory_usd':float(stock[j]*costs[j]),
                            'lost_margin_proxy_usd':float(lost[j]*margin[j]),
                            'holding_proxy_usd':float(stock[j]*costs[j]*config['annual_holding_rate']/365),
                            'order_cost_usd':float(fee*(q[j]>0)),
                            'outlay_usd':float(q[j]*costs[j]+fee*(q[j]>0))})
                trace.append({'date':str(day.date()),'period':'First 16 weeks' if day<cutoff+pd.Timedelta(days=112) else 'Last 16 weeks',
                    'demand':float(demand.sum()),'served':float(shipped.sum()),'lost':float(lost.sum()),
                    'inventory_usd':float(stock@costs),'holding_proxy_usd':float(stock@costs)*config['annual_holding_rate']/365,
                    'lost_margin_proxy_usd':float(lost@margin),'goods_usd':goods,'order_cost_usd':ordering,
                    'total_spend_usd':total,'order_lines':int(np.count_nonzero(q))})
    t=pd.DataFrame(trace)
    metric={'policy':policy,'budget_multiplier':budget/config['base_budget'],'delay_days':delay,'seed':seed,'line_fee_usd':fee,
        'fill_rate_pct':100*t.served.sum()/t.demand.sum(),'average_inventory_usd':t.inventory_usd.mean(),
        'goods_spend_usd':t.goods_usd.sum(),'ordering_cost_usd':t.order_cost_usd.sum(),'total_spend_usd':t.total_spend_usd.sum(),
        'loss_proxy_usd':t.holding_proxy_usd.sum()+t.lost_margin_proxy_usd.sum()+t.order_cost_usd.sum(),
        'lost_units':t.lost.sum(),'order_lines':int(t.order_lines.sum()),'max_solver_gap':max(gaps,default=0),
        'solver_retries':int(retries),'solver_limits':int(limits),'ending_on_hand_usd':float(stock@costs),
        'ending_pipeline_usd':float(sum(q*costs[j] for _,j,q,_ in pipeline))}
    result={'metric':metric,'decisions':logs,'trace':trace}
    if audit:result.update(sku_decisions=sku_decisions,sku_outcomes=sku_outcomes)
    return result

def calibration(y,dates,items,config,method):
    rows=[]
    for split,start,end in [('validation',config['validation_start'],config.get('calibration_validation_end','2017-04-24')),
                             ('test',config['evaluation_start'],config.get('calibration_test_end','2018-02-05'))]:
        for k,day in enumerate(pd.date_range(start,end,freq='W-MON')):
            ix=dates.get_loc(day);history=y[:ix];rate=forecast(history,method);actual=y[ix:ix+7].sum(axis=0)
            blocks,_=block_paths(history,rate,[np.array([1])]*len(items),8300+k,samples=200)
            rng=np.random.default_rng(8300+k);past=history[-84:]
            scale=np.divide(rate,past.mean(axis=0),out=np.zeros(len(items)),where=past.mean(axis=0)>0)
            iid=np.stack([rng.choice(past[:,j],size=(200,7))*scale[j] for j in range(len(items))],axis=2)
            for name,paths in [('Weekly blocks',blocks[:,:7]),('Independent days',iid)]:
                samples=paths.sum(axis=1);lo=np.quantile(samples,.05,axis=0);hi=np.quantile(samples,.95,axis=0)
                for j,sku in enumerate(items.index):
                    rows.append({'split':split,'origin':str(day.date()),'sku':sku,'method':name,'XYZ':items.iloc[j].XYZ,
                        'actual':actual[j],'lower_05':lo[j],'upper_95':hi[j],'inside_90':int(lo[j]<=actual[j]<=hi[j]),
                        'below_upper_95':int(actual[j]<=hi[j]),'width':hi[j]-lo[j]})
    df=pd.DataFrame(rows);df.to_csv(OUT/'calibration_detail.csv',index=False)
    df.groupby(['split','method']).agg(coverage_90=('inside_90','mean'),upper_95_coverage=('below_upper_95','mean'),
        mean_width_units=('width','mean'),sku_weeks=('actual','size')).reset_index().to_csv(OUT/'calibration_summary.csv',index=False)

def main():
    global OUT
    started=time.time()
    config=json.loads((ROOT/(sys.argv[1] if len(sys.argv)>1 else 'config.json')).read_text())
    OUT=ROOT/config.get('output_dir','results_v3');OUT.mkdir(exist_ok=True)
    previous.OUT=OUT
    _,items,_,po,dates,y,weeks,pools,initial,budget,method,_,_=previous.prepare(config)
    config['base_budget']=budget
    for k,w in enumerate(weeks):
        current,_=lead_pools(po,items,w['date']);w['pools']=current
        w['paths'],w['leads']=block_paths(y[:w['t']],w['rate'],current,2026+k,24)
    calibration(y,dates,items,config,method)
    code_hash=hashlib.sha256((Path(__file__).read_bytes()+(ROOT/'timed_planning.py').read_bytes()+json.dumps(config,sort_keys=True).encode())).hexdigest()[:12]
    cache=OUT/'checkpoints'/code_hash;cache.mkdir(parents=True,exist_ok=True)
    results=[]
    scenarios=[(b,d,25) for b in [.7,1.,1.3] for d in [0,7]]+[(1.,0,f) for f in [0,100]]
    for b,delay,fee in scenarios:
        for seed in config['seeds']:
            caps=None
            for pidx,policy in enumerate(POLICIES):
                path=cache/f'b{b}_d{delay}_f{fee}_s{seed}_p{pidx}.json'
                if path.exists():result=json.loads(path.read_text())
                else:
                    result=run_one(items,y,weeks,pools,initial,budget*b,delay,seed,fee,policy,config,caps if pidx==3 else None)
                    path.write_text(json.dumps(result))
                if pidx==0:caps={r['date']:r['total_spend_usd'] for r in result['decisions']}
                results.append(result)
            print(f'Completed b={b} delay={delay} fee={fee} seed={seed}',flush=True)
    metrics=pd.DataFrame([r['metric'] for r in results]);metrics.to_csv(OUT/'runs.csv',index=False)
    keys=['policy','budget_multiplier','delay_days','line_fee_usd']
    metrics.groupby(keys).mean(numeric_only=True).drop(columns=['seed']).reset_index().to_csv(OUT/'scenarios.csv',index=False)
    traces=[];decisions=[]
    for r in results:
        context={k:r['metric'][k] for k in keys+['seed']}
        traces.extend(dict(t,**context) for t in r['trace']);decisions.extend(dict(t,**context) for t in r['decisions'])
    pd.DataFrame(decisions).to_csv(OUT/'decision_audit.csv',index=False)
    t=pd.DataFrame(traces);t.to_csv(OUT/'daily_trace.csv',index=False)
    periods=t.groupby(keys+['seed','period']).agg(demand=('demand','sum'),served=('served','sum'),
        total_spend_usd=('total_spend_usd','sum'),average_inventory_usd=('inventory_usd','mean')).reset_index()
    periods['fill_rate_pct']=100*periods.served/periods.demand
    periods.to_csv(OUT/'period_comparison.csv',index=False)
    summary={'version':3,'created':'2026-12-04','runs':len(metrics),'simulation_skus':len(items),
        'base_budget_usd':budget,'forecast':method,'config':config,'code_hash':code_hash,'runtime_seconds':time.time()-started,
        'source':'Lokad synthetic retailer','business_impact_measured':False,'default_line_fee_usd':25,
        'solver_decisions':int(len(scenarios)*len(config['seeds'])*2*len(weeks))}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    print('DONE',len(metrics),'runs in',round(time.time()-started),'seconds',flush=True)

if __name__=='__main__':main()
