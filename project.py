"""Small command-line entry point. Run python project.py --help."""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys

ROOT=Path(__file__).resolve().parent
FOLDERS=['decision_runs','review_replays','adaptive_runs','stress_runs']

def verify_saved_runs(root=ROOT):
    checked=[]
    for folder in FOLDERS:
        pointer=root/folder/'latest.json'
        if not pointer.exists():continue
        run_id=json.loads(pointer.read_text())['run_id']
        if Path(run_id).name!=run_id or run_id in ['.','..']:raise ValueError('Invalid run identifier')
        run=root/folder/run_id
        m=json.loads((run/'manifest.json').read_text())
        if m['status']!='passed':raise ValueError(f'{folder}: latest run is not passed')
        hashes=m.get('output_sha256') or {k:v['sha256'] for k,v in m.get('files',{}).items()}
        if not hashes:raise ValueError(f'{folder}: no output hashes')
        for name,expected in hashes.items():
            if Path(name).name!=name:raise ValueError('Invalid output path')
            if hashlib.sha256((run/name).read_bytes()).hexdigest()!=expected:raise ValueError(f'{folder}: changed output {name}')
        checked.append((folder,run_id,len(hashes)))
    if not checked:raise ValueError('No saved runs found; run the demo first')
    return checked

def run(*args):
    subprocess.run([sys.executable,*args],cwd=ROOT,check=True)

def main():
    parser=argparse.ArgumentParser(description='Supply Chain Decision Lab: tests, evidence checks and simulation demo')
    parser.add_argument('command',choices=['test','verify','demo','stress'])
    parser.add_argument('--rebuild',action='store_true',help='Rebuild diagnostic recommendations before demo')
    args=parser.parse_args()
    if args.command=='test':run('-m','unittest','discover','-s','.', '-p','test_*.py');return
    if args.command=='verify':
        for folder,run_id,count in verify_saved_runs():print(f'PASS {folder}/{run_id}: {count} output hashes')
        return
    missing=[f'Lokad_{name}.tsv' for name in ['Items','Orders','PurchaseOrders','Suppliers','BOM'] if not (ROOT/'data'/f'Lokad_{name}.tsv').exists()]
    if missing:raise SystemExit('Missing source data. Run python download_data.py first. Files: '+', '.join(missing))
    if args.command=='stress':run('stress_review.py');return
    if args.rebuild or not (ROOT/'decision_runs/latest.json').exists():run('run_decision_pipeline.py')
    verify_saved_runs()
    run('replay_review.py','--demo');run('adaptive_review.py')
    verify_saved_runs()
    print('Demo complete. Read the latest review_replays and adaptive_runs output tables. No orders sent.')

if __name__=='__main__':main()
