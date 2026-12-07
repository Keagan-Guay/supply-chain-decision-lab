"""Build the portable, network-free GitHub Pages dashboard data."""
from pathlib import Path
import csv,json,hashlib

ROOT=Path(__file__).resolve().parent

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    for row in rows:
        for k,v in row.items():
            if k in ['sku','cancelled_sku']:continue
            if v=='':continue
            try:row[k]=float(v)
            except (ValueError,TypeError):pass
    return rows

def latest(folder):return ROOT/folder/json.loads((ROOT/folder/'latest.json').read_text())['run_id']

def main():
    out=ROOT/'docs';out.mkdir(exist_ok=True)
    decision=latest('decision_runs');stress=latest('stress_runs')
    paths={'weekly':ROOT/'dashboard_data/weekly_policy_metrics.csv','queue':decision/'planner_review_queue.csv',
        'cases':stress/'case_results.csv','suppliers':ROOT/'dashboard_data/supplier_metrics.csv',
        'calibration':ROOT/'dashboard_data/forecast_calibration.csv','quality':ROOT/'dashboard_data/data_quality.csv'}
    data={key:read(path) for key,path in paths.items()}
    fields=['scenario','policy','week_start','demand_units','served_units','unmet_units','average_inventory_usd','purchasing_outlay_usd','loss_proxy_usd']
    data['weekly']=[{k:r[k] for k in fields} for r in data['weekly']]
    data['meta']={'built':'2026-12-05','decisionRun':decision.name,'stressRun':stress.name,'source':'Lokad synthetic retailer',
        'hashes':{k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()}}
    assert len(data['weekly'])==1024 and len(data['queue'])==71 and len(data['cases'])==6
    (out/'data.js').write_text('window.LAB_DATA = '+json.dumps(data,allow_nan=False,separators=(',',':')).replace('<','\\u003c')+';\n',encoding='utf-8')
    (out/'.nojekyll').touch()
    print('Dashboard data built:',len(data['weekly']),'weekly records,',len(data['queue']),'review rows,',len(data['cases']),'stress cases')

if __name__=='__main__':main()
