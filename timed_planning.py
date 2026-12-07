"""Version 3: expected receipt dates, block scenarios, and order-line costs.

Future actual receipt dates are never passed into the planning functions.
"""
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix


def block_paths(history,rate,leads,seed,samples=24):
    """Resample aligned complete weeks jointly across SKUs; preserve within-week
    patterns and contemporaneous cross-item dependence. Scale mean to forecast.
    History ends on Sunday and decision is Monday in the study.
    """
    rng=np.random.default_rng(seed)
    n=history.shape[1]
    past=history[-84:]
    blocks=past.reshape(-1,7,n)
    sampled_leads=np.column_stack([np.maximum(1,np.ceil(rng.choice(p,samples))).astype(int) for p in leads])
    horizon=int(sampled_leads.max())+7
    selected=rng.integers(0,len(blocks),size=(samples,int(np.ceil(horizon/7))))
    paths=blocks[selected].reshape(samples,-1,n)[:,:horizon]
    scale=np.divide(rate,past.mean(axis=0),out=np.zeros(n),where=past.mean(axis=0)>0)
    return paths*scale[None,None,:],sampled_leads


def expected_inbound(pending,day,pools,overdue_days=7):
    """pending rows contain ONLY (sku,quantity,order_day), not actual due dates.
    Infer residual delivery time conditional on the order still being pending.
    If all observed leads have elapsed, assume next-review delivery and flag it.
    """
    schedule=[];overdue_units=0
    for sku,qty,placed in pending:
        age=(day-placed).days
        remaining=np.asarray(pools[sku])-age
        conditional=remaining[remaining>0]
        if len(conditional):
            eta=max(1,int(np.ceil(np.median(conditional))))
        else:
            eta=overdue_days;overdue_units+=qty
        schedule.append((eta,sku,qty))
    return schedule,overdue_units


def recoverable_shortages(paths,stock,schedule,new_leads):
    """Replay stock WITHOUT a new order. Only shortages after its sampled arrival
    can be reduced by that order. Late existing receipts cannot cover earlier
    shortages. Returns recoverable and pre-arrival shortages separately.

    For nonperishable lost sales, adding q units at one arrival reduces total
    subsequent lost units by min(q, baseline subsequent shortage). This permits
    a compact exact shortage objective for each sampled path, without a giant
    day-by-day MILP. Holding charges remain an approximation.
    """
    m,h,n=paths.shape
    on_hand=np.tile(stock,(m,1)).astype(float)
    recoverable=np.zeros((m,n));early=np.zeros((m,n))
    arrivals=np.zeros((h,n))
    for offset,sku,qty in schedule:
        if 0<=offset<h:arrivals[offset,sku]+=qty
    for t in range(h):
        on_hand+=arrivals[t]
        demand=paths[:,t,:]
        lost=np.maximum(demand-on_hand,0)
        on_hand=np.maximum(on_hand-demand,0)
        relevant=t<new_leads+7
        recoverable+=lost*(t>=new_leads)*relevant
        early+=lost*(t<new_leads)*relevant
    return recoverable,early


def greedy_costed(need,costs,moq,budget,priority,fee):
    q=np.zeros(len(costs),dtype=int)
    for j in priority:
        wanted=max(0,int(np.ceil(need[j])))
        if wanted==0 or budget<=fee:continue
        units=min(max(wanted,int(moq[j])),int(np.floor((budget-fee+1e-8)/costs[j])))
        if units>=moq[j]:
            q[j]=units;budget-=units*costs[j]+fee
    check_order(q,costs,moq,budget=None,fee=fee)
    return q


def check_order(q,costs,moq,budget,fee):
    q=np.asarray(q,float);costs=np.asarray(costs,float);moq=np.asarray(moq,float)
    if q.ndim!=1 or q.shape!=costs.shape or q.shape!=moq.shape:
        raise ValueError('Order, cost and MOQ must be matching one-dimensional vectors')
    if not all(np.isfinite(a).all() for a in [q,costs,moq]) or not np.isfinite(fee):
        raise ValueError('Order inputs must be finite')
    if (costs<=0).any() or (moq<1).any() or not np.equal(moq,np.floor(moq)).all() or fee<0:
        raise ValueError('Costs must be positive; MOQ positive integers; fees nonnegative')
    if (q<0).any() or not np.equal(q,np.floor(q)).all() or ((q>0)&(q<moq)).any():
        raise ValueError('Orders must be nonnegative integers and meet MOQ')
    total=float(q@costs+fee*np.count_nonzero(q))
    if budget is not None:
        if not np.isfinite(budget) or budget<0 or total>budget+.01:
            raise ValueError('Order exceeds a valid nonnegative cash ceiling')
    return total


def optimise_costed(shortage,costs,margins,moq,budget,fee,holding=.25):
    """Scenario shortage MILP, with fixed per-SKU order-line fee in BOTH budget
    and objective. Retry difficult cases; report the retained feasible gap.
    Fee is an assumed administration/handling charge, not measured freight.
    """
    m,n=shortage.shape
    maximum=np.ceil(shortage.max(axis=0)).astype(int)
    maximum=np.where(maximum>0,np.maximum(maximum,moq),0)
    rows=[];cols=[];values=[]
    def add(r,c,v):rows.append(r);cols.append(c);values.append(v)
    for j in range(n):
        add(0,j,costs[j]);add(0,n+j,fee)
        add(1+j,j,1);add(1+j,n+j,-maximum[j])
        add(1+n+j,j,-1);add(1+n+j,n+j,moq[j])
    for k in range(m):
        for j in range(n):
            row=1+2*n+k*n+j
            add(row,j,-1);add(row,2*n+k*n+j,-1)
    a=coo_matrix((values,(rows,cols)),shape=(1+2*n+m*n,2*n+m*n)).tocsc()
    upper=np.r_[budget,np.zeros(2*n),-shortage.ravel()]
    objective=np.r_[costs*holding*7/365+costs*1e-8,np.full(n,fee),np.tile(np.maximum(margins,0),m)/m]
    kwargs={'c':objective,'integrality':np.r_[np.ones(2*n),np.zeros(m*n)],
        'bounds':Bounds(np.zeros(2*n+m*n),np.r_[maximum,np.ones(n),np.full(m*n,np.inf)]),
        'constraints':LinearConstraint(a,np.full(len(upper),-np.inf),upper)}
    solved=milp(**kwargs,options={'time_limit':2,'mip_rel_gap':.005})
    retried=False
    if solved.x is None or (solved.status!=0 and solved.mip_gap>.005):
        retry=milp(**kwargs,options={'time_limit':10,'mip_rel_gap':.005});retried=True
        if retry.x is not None and (solved.x is None or retry.fun<solved.fun):solved=retry
    if solved.x is None:raise RuntimeError(solved.message)
    q=np.rint(solved.x[:n]).astype(int)
    check_order(q,costs,moq,budget,fee)
    return q,{'gap':float(solved.mip_gap),'status':int(solved.status),'retried':retried}
