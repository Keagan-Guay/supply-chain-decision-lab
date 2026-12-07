"""Render a local report, chart and measured resume wording from saved results."""
from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).parent
R=ROOT/'results'
def records(name):
    return json.loads(pd.read_csv(R/name,dtype={'sku':str}).to_json(orient='records'))

def main():
    summary=json.loads((R/'summary.json').read_text())
    data={'summary':summary,'scenarios':records('scenario_summary.csv'),
        'runs':records('simulation_runs.csv'),'plan':records('purchase_recommendations.csv'),
        'suppliers':records('supplier_scorecard.csv'),'exceptions':records('manual_review.csv'),
        'forecasts':records('forecast_benchmarks.csv')}
    opt=[r for r in data['runs'] if r['policy']=='Stochastic optimiser']
    data['solver_check']={'max_gap':max(r['max_solver_gap'] for r in opt),
        'limited_decisions':sum(r['solver_limit_count'] for r in opt)}
    content=(ROOT/'report_template.html').read_text(encoding='utf-8')
    content=content.replace('__PROJECT_DATA__',json.dumps(data,allow_nan=False).replace('<','\\u003c'))
    (ROOT/'index.html').write_text(content,encoding='utf-8')
    trace=pd.read_csv(R/'daily_trace.csv',parse_dates=['date'])
    fig,axes=plt.subplots(2,1,figsize=(12,6.5),sharex=True,layout='constrained')
    colors={'ABC order-up-to':'#b86a20','Risk-priority':'#336bd1','Stochastic optimiser':'#007b70'}
    for name,g in trace.groupby('policy',sort=False):
        g=g.set_index('date')
        axes[0].plot(g.index,g.on_hand_value_usd/1000,label=name,color=colors[name],linewidth=1.5)
        w=g.lost_units.resample('W-SUN').sum()
        axes[1].plot(w.index,w,label=name,color=colors[name],linewidth=1.8)
    axes[0].set_ylabel('On-hand value (USD thousands)');axes[1].set_ylabel('Unmet units / week')
    for ax in axes:
        ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
    axes[0].legend(loc='upper left',ncols=3,fontsize=9)
    axes[1].set_xlabel('Evaluation date · 100% budget · normal leads · seed 11')
    fig.savefig(R/'policy_trace.png',dpi=160)
    plt.close(fig)
    frame=pd.DataFrame(data['scenarios'])
    base=frame[frame.budget_multiplier.eq(1)&frame.delay_days.eq(0)].set_index('policy')
    a=base.loc['ABC order-up-to'];o=base.loc['Stochastic optimiser']
    fill=o.fill_rate_pct-a.fill_rate_pct
    inventory=(o.average_inventory_usd/a.average_inventory_usd-1)*100
    proxy=(o.economic_loss_proxy_usd/a.economic_loss_proxy_usd-1)*100
    text=f'''LOKAD INVENTORY & PURCHASING LAB — VERIFIED STUDY RESULTS
All outcomes below are counterfactual simulation on fictitious retailer data.
No measured business savings, employer deployment or achieved real-world service.

{summary['raw_sales_lines']:,} source sales lines; {summary['purchase_order_lines']:,} PO lines.
{summary['simulation_skus']} frozen SKUs, 224 scored days after 56 warmup days.
54 runs: 3 policies x 3 budgets x 2 lead-time scenarios x 3 random seeds.
Forecast selected using validation only: {summary['forecast_chosen']}.

BASE SCENARIO: full starting-demand budget, normal lead times, mean of 3 seeds.
ABC fill: {a.fill_rate_pct:.2f}%; optimiser fill: {o.fill_rate_pct:.2f}%.
Fill difference: {fill:+.2f} percentage points.
ABC average inventory: USD {a.average_inventory_usd:,.2f}.
Optimiser average inventory: USD {o.average_inventory_usd:,.2f} ({inventory:+.2f}%).
Economic-loss proxy change vs ABC: {proxy:+.2f}%.
Interpret fill, inventory and proxy together; the proxy is not realised savings.
'''
    (R/'RESULTS.txt').write_text(text,encoding='utf-8')
    resume=f'''DRAFT RESUME ENTRY — AFTER YOU RUN, REVIEW AND CAN EXPLAIN THE WORK

Inventory Replenishment & Supplier Risk | Python, Pandas, SciPy/HiGHS
- Built an AI-assisted inventory decision-support case study using Lokad's
  synthetic sales, stock, supplier MOQ and purchasing records; validated temporal
  joins and evaluated {summary['simulation_skus']} established SKUs over 32 test weeks.
- Compared three replenishment policies across 54 budget/lead-time simulation
  runs; formulated integer purchasing decisions under budget and supplier MOQ
  constraints, with empirical demand and delivery-time scenarios.
- Produced a purchase-review queue, supplier lead-time scorecard and an
  interactive report showing service, inventory investment and cash commitments.

OPTIONAL QUANTIFIED BULLET — KEEP THE QUALIFIER AND TRADE-OFF
- In the base synthetic-data simulation, the optimiser achieved {o.fill_rate_pct:.1f}%
  unit fill rate versus {a.fill_rate_pct:.1f}% for ABC-first buying, with
  {inventory:+.1f}% average inventory value across three matched delivery-path seeds.

This is not actual business impact. Do not write "saved money at TSMC/Amazon",
"deployed", or "improved real service". Do not claim you personally completed
the implementation until you have run it, understood it and reviewed the results.
'''
    (ROOT/'RESUME_BULLETS.txt').write_text(resume,encoding='utf-8')
    print(text)

if __name__=='__main__':main()
