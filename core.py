"""Inventory decisions: temporal data access, bootstrap demand, and purchasing.

The core is deliberately separate from the report. All money is source USD.
No functions transmit orders, create accounts, or contact suppliers.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix

METHODS = {'Mean 4w':28, 'Mean 8w':56, 'Mean 13w':91}

def load_data(folder):
    names = ['Items','Orders','PurchaseOrders','Suppliers','BOM']
    tables = {n:pd.read_csv(Path(folder)/f'Lokad_{n}.tsv', sep='\t',
        dtype={'Id':str,'Bundle':str,'Part':str}) for n in names}
    items, sales, po, suppliers, bom = (tables[n] for n in names)
    audit = [{'check':f'{n} rows','value':len(tables[n]),'treatment':'Source row count'} for n in names]
    assert items.Id.is_unique and suppliers.Supplier.dropna().is_unique
    assert set(sales.Id).issubset(set(items.Id)) and set(po.Id).issubset(set(items.Id))
    assert set(bom.Part).issubset(set(items.Id)) and set(bom.Bundle).issubset(set(items.Id))
    assert sales.Currency.eq('USD').all() and po.Currency.eq('USD').all()
    assert items.SellCurrency.eq('USD').all()
    sales['Date'] = pd.to_datetime(sales.Date)
    po['Date'] = pd.to_datetime(po.Date)
    po['DeliveryDate'] = pd.to_datetime(po.DeliveryDate, errors='coerce')
    po['lead_days'] = (po.DeliveryDate-po.Date).dt.days
    for label, value, treatment in [
        ('Zero quantity sales',int(sales.Quantity.eq(0).sum()),'Excluded; zero demand dates retained through calendar reindexing'),
        ('Negative open-order snapshots',int(items.StockOnOrder.lt(0).sum()),'Quarantined from snapshot purchase recommendations'),
        ('Missing supplier in catalogue',int(items.Supplier.isna().sum()),'Bundle rows excluded from supplier ordering'),
        ('Invalid purchase lead times',int((po.lead_days.lt(0)|po.lead_days.isna()).sum()),'Excluded from empirical lead-time pools'),
        ('Sales SKUs',sales.Id.nunique(),'Historical assortment coverage'),
        ('Bundle sales lines',int(sales.Id.isin(bom.Bundle).sum()),'No bundle demand assumed when absent'),
    ]:
        audit.append({'check':label,'value':value,'treatment':treatment})
    sales = sales[sales.Quantity>0].copy()
    items = items.merge(suppliers.dropna(subset=['Supplier']),on='Supplier',how='left',validate='many_to_one').set_index('Id')
    return items, sales, po, bom, pd.DataFrame(audit)

# Time-series candidates (added after the moving-average baselines). Each returns a
# flat daily rate: the mean of the next FORECAST_WEEKS weekly forecasts divided by 7,
# so every method is scored and used identically.
TS_METHODS = ['Seasonal naive 52w', 'Croston SBA', 'ETS damped', 'Holt-Winters 52w', 'SARIMA']
ALL_METHODS = list(METHODS) + TS_METHODS
FORECAST_WEEKS = 4
MAX_WEEKS = 156

def weekly_history(history, weeks=MAX_WEEKS):
    """Aggregate daily demand into whole weeks aligned to the END of the history."""
    k = min(history.shape[0] // 7, weeks)
    return history[history.shape[0]-7*k:].reshape(k, 7, -1).sum(axis=1) if k else np.zeros((0, history.shape[1]))

def _moving13(history):
    return history[-91:].mean(axis=0)

def _seasonal_naive(history):
    w = weekly_history(history, 60)
    if len(w) < 56:
        return _moving13(history)
    return w[len(w)-52:len(w)-52+FORECAST_WEEKS].mean(axis=0) / 7

def _croston_sba(history, alpha=0.1):
    w = weekly_history(history)
    out = np.zeros(w.shape[1])
    for j in range(w.shape[1]):
        x = w[:, j]; nz = np.flatnonzero(x > 0)
        if len(nz) == 0:
            continue
        z = x[nz[0]]; p = float(nz[0] + 1); gap = 1
        for v in x[nz[0]+1:]:
            if v > 0:
                z += alpha*(v - z); p += alpha*(gap - p); gap = 1
            else:
                gap += 1
        out[j] = (1 - alpha/2) * z / p / 7
    return out

def _smooth(history, seasonal):
    """Damped-trend exponential smoothing per SKU; falls back to the 13-week mean on failure."""
    import warnings
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    w = weekly_history(history)
    base = _moving13(history)
    out = base.copy()
    use_seasonal = seasonal and len(w) >= 104
    for j in range(w.shape[1]):
        x = w[:, j]
        if x.sum() <= 0 or (x > 0).sum() < 8:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                if use_seasonal:
                    fit = ExponentialSmoothing(x + 1e-6, trend='add', damped_trend=True, seasonal='add',
                                               seasonal_periods=52, initialization_method='heuristic').fit()
                else:
                    fit = ExponentialSmoothing(x, trend='add', damped_trend=True,
                                               initialization_method='estimated').fit()
                f = fit.forecast(FORECAST_WEEKS)
            if np.all(np.isfinite(f)):
                out[j] = max(0.0, float(np.mean(f))) / 7
        except Exception:
            pass
    return out

def _sarima(history):
    import warnings
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    w = weekly_history(history)
    base = _moving13(history)
    out = base.copy()
    if len(w) < 104:
        return out
    for j in range(w.shape[1]):
        x = w[:, j]
        if x.sum() <= 0 or (x > 0).sum() < 8:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                fit = SARIMAX(x, order=(1, 0, 1), seasonal_order=(0, 1, 0, 52),
                              enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=50)
                f = fit.forecast(FORECAST_WEEKS)
            if np.all(np.isfinite(f)):
                out[j] = max(0.0, float(np.mean(f))) / 7
        except Exception:
            pass
    return out

def forecast(history, method):
    """Daily rate, computed only from the supplied history before the decision."""
    if method in METHODS:
        return history[-METHODS[method]:].mean(axis=0)
    if method == 'Seasonal naive 52w':
        return _seasonal_naive(history)
    if method == 'Croston SBA':
        return _croston_sba(history)
    if method == 'ETS damped':
        return _smooth(history, False)
    if method == 'Holt-Winters 52w':
        return _smooth(history, True)
    if method == 'SARIMA':
        return _sarima(history)
    raise KeyError(method)

def lead_pools(po, items, cutoff):
    """A delivery outcome is usable only after it actually occurred."""
    observed = po[(po.DeliveryDate < cutoff) & (po.Date < cutoff) &
        (po.DeliveryDate >= cutoff-pd.Timedelta(days=365)) & po.lead_days.ge(0)]
    by_sku = {k:np.maximum(1,g.lead_days.to_numpy(float)) for k,g in observed.groupby('Id')}
    by_supplier = {k:np.maximum(1,g.lead_days.to_numpy(float)) for k,g in observed.groupby('Supplier')}
    pools, sources = [], []
    for sku,row in items.iterrows():
        if len(by_sku.get(sku,[])) >= 5:
            pools.append(by_sku[sku]); sources.append('SKU receipts')
        elif len(by_supplier.get(row.Supplier,[])) >= 5:
            pools.append(by_supplier[row.Supplier]); sources.append('Supplier receipts')
        else:
            pools.append(np.array([max(1,row.SupplierLeadTime)])); sources.append('Catalogue fallback')
    return pools, sources

def demand_samples(history, rate, pools, seed, samples=24):
    """Empirical lead time + 7 review days; rescaled empirical daily demand.
    IID sampling is an explicit approximation, not a calibrated service promise.
    """
    rng = np.random.default_rng(seed)
    past = history[-84:]
    result = np.zeros((samples,history.shape[1]))
    horizons = np.zeros(history.shape[1])
    for j,pool in enumerate(pools):
        leads = np.ceil(rng.choice(pool,samples)).astype(int)
        protection = leads+7
        horizons[j] = protection.mean()
        scale = rate[j]/past[:,j].mean() if past[:,j].mean()>0 else 0
        draws = rng.choice(past[:,j],size=(samples,int(protection.max())),replace=True)*scale
        result[:,j] = (draws*(np.arange(draws.shape[1])[None,:]<protection[:,None])).sum(axis=1)
    return result,horizons

def greedy_orders(target, position, costs, moq, budget, priority):
    """Order up to target in the supplied priority order, respecting per-SKU MOQ."""
    q = np.zeros(len(costs), dtype=int)
    for j in priority:
        needed = max(0,int(np.ceil(target[j]-position[j])))
        if not needed:
            continue
        quantity = min(max(needed,int(moq[j])),int(np.floor((budget+1e-8)/costs[j])))
        if quantity >= moq[j]:
            q[j] = quantity
            budget -= quantity*costs[j]
    return q

def optimise_orders(samples, position, costs, margins, moq, budget, horizons,
                    annual_holding=.25, time_limit=2):
    """Minimise expected unmet-demand margin proxy + incremental holding charge.

    q: integer ordered units; b: order/no-order binary; u: scenario shortages.
    q + u >= sampled demand - inventory position
    MOQ*b <= q <= maximum*b, total purchase cost <= budget.
    Unlike a single weighted-target objective, the shortage reward diminishes
    as more demand scenarios become covered. No arbitrary ABC utility weights.
    """
    m,n = samples.shape
    need = samples-position[None,:]
    maximum = np.maximum(0,np.ceil(need.max(axis=0))).astype(int)
    maximum = np.where(maximum>0,np.maximum(maximum,moq),0)
    # q[0:n], b[n:2n], u[2n:2n+mn]
    rows,cols,vals = [],[],[]
    def add(row,col,value):
        rows.append(row);cols.append(col);vals.append(value)
    for j in range(n):
        add(0,j,costs[j])
        add(1+j,j,1);add(1+j,n+j,-maximum[j])
        add(1+n+j,j,-1);add(1+n+j,n+j,moq[j])
    for k in range(m):
        for j in range(n):
            row=1+2*n+k*n+j
            add(row,j,-1);add(row,2*n+k*n+j,-1)
    matrix=coo_matrix((vals,(rows,cols)),shape=(1+2*n+m*n,2*n+m*n)).tocsc()
    upper=np.r_[budget,np.zeros(2*n),-need.ravel()]
    objective=np.r_[costs*annual_holding*horizons/365+costs*1e-8,
                    np.zeros(n),np.tile(np.maximum(margins,0),m)/m]
    solved=milp(objective,integrality=np.r_[np.ones(2*n),np.zeros(m*n)],
        bounds=Bounds(np.zeros(2*n+m*n),np.r_[maximum,np.ones(n),np.full(m*n,np.inf)]),
        constraints=LinearConstraint(matrix,np.full(len(upper),-np.inf),upper),
        options={'time_limit':time_limit,'mip_rel_gap':.005})
    if solved.x is None:
        raise RuntimeError(f'No feasible optimiser solution: {solved.message}')
    q=np.rint(solved.x[:n]).astype(int)
    validate_order(q,costs,moq,budget)
    return q,{'status':int(solved.status),'gap':float(solved.mip_gap),'objective':float(solved.fun)}

def validate_order(q,costs,moq,budget):
    assert np.all(q>=0) and np.allclose(q,np.round(q))
    assert np.all((q==0)|(q>=moq))
    assert q@costs <= budget+.01

def fulfil(stock,demand):
    shipped=np.minimum(stock,demand)
    closing=stock-shipped
    lost=demand-shipped
    assert np.all(closing>=-1e-8) and np.all(lost>=-1e-8)
    assert np.allclose(stock,closing+shipped)
    assert np.allclose(demand,shipped+lost)
    return closing,shipped,lost

def explode_bundles(order_lines,bom):
    """Optional one-level BOM transformation, independently tested.
    Not used to invent bundle demand in this source, which has no bundle orders.
    """
    bundle_ids=set(bom.Bundle)
    if set(bom.Part)&bundle_ids:
        raise ValueError('Nested BOM needs recursive expansion; unsupported here.')
    direct=order_lines[~order_lines.Id.isin(bundle_ids)].copy()
    kits=order_lines[order_lines.Id.isin(bundle_ids)].merge(bom,left_on='Id',right_on='Bundle')
    if kits.empty:
        return direct
    kits['Id']=kits.Part
    kits['Quantity']=kits.Quantity_x*kits.Quantity_y
    return pd.concat([direct,kits[direct.columns]],ignore_index=True)
