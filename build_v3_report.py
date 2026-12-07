"""Build the v3 decision study without changing the archived v2 evidence."""
from pathlib import Path
import json,shutil
import pandas as pd
ROOT=Path(__file__).parent
R=ROOT/'results_v3'

def records(name):
    return json.loads(pd.read_csv(R/name).to_json(orient='records'))

def main():
    summary=json.loads((R/'summary.json').read_text())
    runs=pd.read_csv(R/'runs.csv')
    opt=runs[runs.policy.str.contains('optimiser')]
    data={'summary':summary,'scenarios':records('scenarios.csv'),'runs':records('runs.csv'),
          'calibration':records('calibration_summary.csv'),'periods':records('period_comparison.csv'),
          'solver':{'max_gap':float(opt.max_solver_gap.max()),'retries':int(opt.solver_retries.sum()),
                    'limits':int(opt.solver_limits.sum())}}
    content=(ROOT/'v3_template.html').read_text(encoding='utf-8').replace('__DATA__',json.dumps(data,allow_nan=False).replace('<','\\u003c'))
    if not (ROOT/'index_v2.html').exists():shutil.copyfile(ROOT/'index.html',ROOT/'index_v2.html')
    (ROOT/'index.html').write_text(content,encoding='utf-8')
    base=runs[runs.budget_multiplier.eq(1)&runs.delay_days.eq(0)&runs.line_fee_usd.eq(25)].groupby('policy').mean(numeric_only=True)
    a=base.loc['Timing-aware ABC'];o=base.loc['Timing-aware optimiser'];c=base.loc['ABC-spend-capped optimiser']
    wording=f'''SUPPLY CHAIN DECISION LAB — VERSION 3
Synthetic-data portfolio study; no measured company savings or live deployment.

Completed {len(runs)} simulations, 71 SKUs, 32 evaluation weeks, three lead-time seeds.
Base scenario: normal lead times, 100% weekly budget, assumed USD25 order-line cost.
ABC: {a.fill_rate_pct:.2f}% fill; USD{a.total_spend_usd:,.0f} total purchasing outlay.
Optimiser: {o.fill_rate_pct:.2f}% fill; USD{o.total_spend_usd:,.0f} total purchasing outlay.
ABC-spend-capped optimiser: {c.fill_rate_pct:.2f}% fill; USD{c.total_spend_usd:,.0f} outlay.
Spend-capped fill difference: {c.fill_rate_pct-a.fill_rate_pct:+.2f} percentage points.
Maximum retained solver gap: {opt.max_solver_gap.max():.2%}.

Resume wording (use after you can explain and reproduce the project):
Built and evaluated a Python inventory-planning prototype on Lokad synthetic data,
modelling uncertain demand, supplier lead times, dated inbound receipts, MOQ,
weekly cash limits and order-line costs across 96 policy/scenario/seed runs.
Compared a mixed-integer purchasing optimiser against ABC and risk-priority
policies, including a benchmark capped at ABC's actual weekly purchasing outlay;
documented prediction-interval coverage, solver gaps and model limitations.

Optional measured result, always retaining "in simulation":
Under the base scenario, the spend-capped optimiser achieved {c.fill_rate_pct:.1f}%
unit fill versus {a.fill_rate_pct:.1f}% for ABC in simulation, without exceeding
ABC's weekly purchasing outlay. This is a single defined scenario, not a universal gain.
'''
    (R/'RESULTS.txt').write_text(wording,encoding='utf-8')
    (ROOT/'RESUME_BULLETS_V3.txt').write_text(wording,encoding='utf-8')
    print(wording)

if __name__=='__main__':main()
