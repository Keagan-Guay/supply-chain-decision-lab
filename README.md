# Supply Chain Decision Lab

**A purchasing decision workflow: allocate a limited budget, explain each SKU recommendation, review it, and measure what happens after future orders adapt.**

Built by Keagan Guay using Lokad's synthetic retailer dataset. This is a portfolio simulation, not a production purchasing system or evidence of realised savings.

## The business question

Can we fulfil more demand without giving the purchasing policy more cash—and can a planner see the consequences of overriding it?

The workflow joins demand forecasting, supplier lead-time uncertainty, MOQ-constrained optimisation, budget controls, human review and outcome evaluation. Its most useful finding is a trade-off: **higher unit service does not always mean a better economic result.**

## Evidence

| Experiment | Finding | Boundary |
|---|---|---|
| Default policy comparison | Capped optimiser: 74.90% fill versus ABC's 63.82%; 17.2% less average inventory | 71 SKUs, 32 scored weeks, three lead-time seeds; synthetic demand history |
| Matched robustness check | Service improved in all 24 scenario/seed pairs, but the loss proxy worsened at 70% budget | Eight tested scenarios; not independent demand histories |
| Planner-change demonstration | Replanning reduced additional unmet demand from 350 to 252 units after a hypothetical cancellation | One event/seed; economic loss still worsened |
| Six-case recovery coverage | Replanning reduced the added unmet demand in 4/6 cases, but reduced the added loss proxy in only 3/6 | Two budgets, three specified dates, seed 11; reused history, not a fresh holdout |
| Earlier-period backtest (frozen policy) | Same policies and 13-week forecast, shifted one year earlier (July 2016 to Feb 2017, 62 SKUs): capped optimiser 78.7% fill vs ABC 67.2%, and better than ABC in all 24 scenario/seed pairs on fill, inventory and loss proxy | Not a true holdout: the design was developed while looking at 2017 data. The 2017 finding that loss worsens at 70% budget did **not** repeat here, so treat it as unstable |
| Forecast method test (time-series candidates) | Seasonal naive, Croston SBA, damped ETS, Holt-Winters and SARIMA were scored beside the moving averages. Seasonal naive won on **validation** WAPE (75.4% vs 79.9% for the 13-week mean), but it under-forecasts (bias -35% validation, -17% test), so absolute fill fell sharply: ABC 63.8% to 40.2%, capped optimiser 74.9% to 58.0% (default scenario). The capped optimiser still beat ABC in 24/24 scenario/seed pairs on fill and inventory (21/24 on loss proxy), by +17.8 pp | Lower WAPE did not mean better decisions. The 13-week mean stays the headline planner; seasonal naive is reported as a sensitivity run (`results_v3_seasonal/`, `backtest_2016_seasonal/`). Test WAPE stays high for every method (85% to 92%) |

Purchasing ceilings match ABC's actual weekly outlay. They do not require identical spending or stock mix. The economic proxy combines assumed lost margin, holding costs and order-line fees; it is not accounting profit. Full values and caveats are in `V3_METHODS.txt`, `DECISION_WORKFLOW.txt` and `ADAPTIVE_RESULTS.txt`.

## Power BI dashboard

A three-page Power BI report over the saved simulation results (synthetic retailer; simulation study, not realised savings). One scenario picker drives the first two pages. In the report, "Capped optimiser" is the ABC-spend-capped optimiser, "ABC rule" is timing-aware ABC, and "Uncapped optimiser" and "Risk rule" are the timing-aware optimiser and risk policies. To open it, download the repository, open `powerbi/SupplyChainDecision.pbip` in Power BI Desktop and choose **Refresh now**; the data is stored inside the project, so no connection or account is needed.

![Decision overview: fill rate, inventory and outlay against the ABC rule](docs/powerbi/overview.jpg)

![Policy trade-offs: fill rate and spend for all four policies](docs/powerbi/policies.jpg)

![Evidence and limits: lead times, forecast calibration, repeat seeds and data checks](docs/powerbi/evidence.jpg)

## Interactive HTML dashboard

![Policy overview](docs/img/dashboard_overview.png)

| Purchasing desk | Override impact | Evidence and limits |
|---|---|---|
| ![Purchasing desk](docs/img/dashboard_decisions.png) | ![Override impact](docs/img/dashboard_impact.png) | ![Evidence](docs/img/dashboard_evidence.png) |

The dashboard is static, so it can be hosted free with GitHub Pages (Settings, Pages, deploy from `main`, folder `/docs`).

## Explore in five minutes

1. Open **docs/index.html** in a browser for the four-page dashboard (policy overview, purchasing desk, override impact, evidence and limits). It runs from bundled data, needs no server, and edits stay in browser memory until exported. **index.html** in the root is the older policy report.
2. Open **START_HERE.txt** for commands and the workflow.
3. Inspect the latest `decision_runs/…/planner_review_queue.csv`: it starts Pending, with no invented human approval.
4. Compare fixed versus adaptive results in `adaptive_runs/…/adaptive_impact.csv`.

The page design and the tables behind the dashboard are described in `dashboard_data/RECREATE_DASHBOARD.txt`.

## Run

From this directory, using Python with the dependencies installed:

```bash
python -m pip install -r requirements.txt
python project.py test
python project.py verify
```

The tests use small fixtures and do not need the raw dataset. `verify` checks the saved evidence against output hashes; it does not recompute the experiments.

To reproduce the model workflow:

```bash
python download_data.py
python project.py demo --rebuild
python project.py stress
# earlier-period backtest (about 10 minutes), writes to backtest_2016/
python run_v3.py config_backtest_2016.json
# forecast candidates: score each method, then merge and choose on validation only
python forecast_benchmark.py config.json --method "ETS damped"
python forecast_benchmark.py config.json --merge
python run_v3.py config_seasonal.json   # sensitivity run with the validation-selected forecast
```

Downloading needs network access. Optimisation may take several minutes. `demo` labels its cancellation as hypothetical. For an actual user-entered review, follow `DECISION_WORKFLOW.txt`. No command places real orders.

The tested environment versions are recorded in `requirements-tested.txt`. Dependency installation on a fresh external machine has not been verified; broad supported ranges are in `requirements.txt`.

The portfolio release passes 41 tests, including review rejection, baseline reconciliation, arrival timing, adaptive state handling and evidence integrity. Eleven validation/audit tests also pass with Python assertions disabled. `PORTFOLIO_READINESS.txt` records the release boundary and six-case findings.

## Where to look in the code

| File | Responsibility |
|---|---|
| `core.py`, `run_project.py` | Data preparation, historical cutoffs, forecast selection |
| `forecast_benchmark.py` | Scores every forecast candidate on validation and test; selects on validation only |
| `timed_planning.py` | Arrival-aware shortages, MOQ/cash constraints, mixed-integer optimisation |
| `run_decision_pipeline.py` | SKU recommendations, realised simulation attribution and run manifests |
| `review_orders.py` | Validate planner edits against authoritative quantities, prices and budgets |
| `replay_review.py` | Isolate a change while holding later orders fixed |
| `adaptive_review.py` | Compare original/reviewed paths with subsequent replanning |
| `stress_review.py` | Six specified cancellation cases; protocol saved before the batch |
| `project.py` | Test, verify, demo and stress commands |

## Data and limits

Source: [Lokad one-echelon sample](https://docs.lokad.com/gallery/dataset-one-echelon-2017/). `download_data.py` records archived source URLs and hashes. Raw source data is excluded from this repository/package; no open redistribution licence is asserted.

- This is retail replenishment, not semiconductor fab capacity or production-yield modelling.
- Recorded sales stand in for demand. Unobserved lost demand is unknown.
- Weekly-block forecast intervals under-cover: 84.5% versus a 90% central-coverage target. An independent-days interval reaches 90.6% on the same test weeks (`results_v3/calibration_summary.csv`) but is not yet used by the planner; wiring it in is untested. The earlier-period backtest shows the same pattern (82.7% vs 86.6%).
- Data ends in February 2018, so no later period exists for a holdout; the backtest above is the closest available check.
- The test history has been inspected during development. New model improvements need fresh or nested evaluation before generalisation claims.
- Optimisation is time limited, so independent solver reruns may differ slightly. Fixed-schedule replay reconciles against its own source run.
- The next meaningful validation is an authorised real-data pilot with a planner—not extra dashboard decoration.
