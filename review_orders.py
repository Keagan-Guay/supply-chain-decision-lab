"""Validate a human-edited review against the original recommendation file.
Writes a simulation-only reviewed order plan; does not place orders.
python review_orders.py ORIGINAL.csv REVIEWED.csv OUTPUT.csv
"""
import sys
import numpy as np
import pandas as pd
from timed_planning import check_order

def validate_review(original,reviewed):
    keys=['date','sku','policy','budget_multiplier','seed','delay_days','line_fee_usd']
    if original.empty or original.duplicated(keys).any() or reviewed.duplicated(keys).any():
        raise ValueError('Empty original or duplicate decision keys')
    numeric=['recommended_units','moq','unit_cost_usd','weekly_spend_ceiling_usd','line_fee_usd']
    if not np.isfinite(original[numeric].to_numpy(float)).all():raise ValueError('Nonfinite source financial or quantity fields')
    if len(original[[k for k in keys if k!='sku']].drop_duplicates())!=1:
        raise ValueError('Review must contain one scenario, policy and decision date')
    edits=['review_status','approved_units','review_reason','reviewer','reviewed_at_utc']
    joined=original.drop(columns=edits,errors='ignore').merge(reviewed[keys+edits],on=keys,how='outer',validate='one_to_one',indicator=True)
    if not joined['_merge'].eq('both').all():raise ValueError('Review missing or adding SKU decisions')
    if not joined.review_status.isin(['Approve','Adjust','Reject']).all():
        raise ValueError('Every row must be Approve, Adjust or Reject; Pending is not executable')
    for col in ['review_reason','reviewer','reviewed_at_utc']:
        if joined[col].fillna('').astype(str).str.strip().eq('').any():raise ValueError(f'Missing {col}')
    if pd.to_datetime(joined.reviewed_at_utc,utc=True,errors='coerce').isna().any():raise ValueError('Invalid review timestamp')
    q=pd.to_numeric(joined.approved_units,errors='coerce').to_numpy()
    if not np.isfinite(q).all() or (q<0).any() or not np.equal(q,np.floor(q)).all():raise ValueError('Quantities must be finite nonnegative integers')
    if ((q>0)&(q<joined.moq.to_numpy())).any():raise ValueError('Adjusted quantity violates MOQ')
    if ((joined.review_status=='Approve')&(q!=joined.recommended_units)).any():raise ValueError('Approve must keep recommended quantity')
    if ((joined.review_status=='Reject')&(q!=0)).any():raise ValueError('Reject must have zero quantity')
    ceiling=joined.weekly_spend_ceiling_usd
    if ceiling.nunique()!=1:raise ValueError('Inconsistent budget ceiling')
    if joined.line_fee_usd.nunique()!=1:raise ValueError('Inconsistent line fees')
    check_order(q,joined.unit_cost_usd.to_numpy(),joined.moq.to_numpy(),float(ceiling.iloc[0]),float(joined.line_fee_usd.iloc[0]))
    joined['reviewed_outlay_usd']=q*joined.unit_cost_usd+(q>0)*joined.line_fee_usd
    if joined.reviewed_outlay_usd.sum()>ceiling.iloc[0]+.01:raise ValueError('Reviewed basket exceeds weekly cash ceiling')
    joined['approved_units']=q.astype(int)
    joined['execution_status']='Simulation only; not submitted'
    return joined.drop(columns='_merge')

if __name__=='__main__':
    if len(sys.argv)!=4:raise SystemExit(__doc__)
    result=validate_review(pd.read_csv(sys.argv[1],dtype={'sku':str}),pd.read_csv(sys.argv[2],dtype={'sku':str}))
    result.to_csv(sys.argv[3],index=False)
    print(f'Validated {len(result)} rows; outlay USD{result.reviewed_outlay_usd.sum():,.2f}. No orders sent.')
