import itertools
import unittest
import numpy as np
import pandas as pd
from core import (optimise_orders,greedy_orders,fulfil,lead_pools,
                  forecast,explode_bundles,validate_order)

class DecisionTests(unittest.TestCase):
    def test_optimizer_matches_exhaustive_economic_objective(self):
        samples=np.array([[2.,8.],[8.,2.],[5.,5.]])
        pos=np.array([1.,1.]);cost=np.array([2.,3.]);margin=np.array([4.,7.])
        moq=np.array([2,3]);horizon=np.array([10.,10.]);budget=15.
        q,_=optimise_orders(samples,pos,cost,margin,moq,budget,horizon,time_limit=5)
        def objective(x):
            return (np.maximum(samples-pos-x,0)*margin).mean(axis=0).sum()+(x*cost*.25*horizon/365).sum()+(x*cost*1e-8).sum()
        candidates=[np.array(q) for q in itertools.product([0,2,3,4,5,6,7],[0,3,4,5,6,7]) if np.array(q)@cost<=budget]
        self.assertAlmostEqual(objective(q),min(map(objective,candidates)),places=6)

    def test_no_budget_means_no_orders(self):
        q,_=optimise_orders(np.array([[10.,10.]]),np.zeros(2),np.ones(2),np.ones(2),np.ones(2),0,np.ones(2)*7)
        self.assertEqual(q.sum(),0)

    def test_stock_already_covers_demand(self):
        q,_=optimise_orders(np.array([[10.,10.]]),np.ones(2)*20,np.ones(2),np.ones(2),np.ones(2),100,np.ones(2)*7)
        self.assertEqual(q.sum(),0)

    def test_greedy_obeys_minimum_and_budget(self):
        q=greedy_orders(np.array([5.,10.]),np.zeros(2),np.array([2.,3.]),np.array([4,3]),10,[0,1])
        np.testing.assert_array_equal(q,[5,0]);validate_order(q,np.array([2.,3.]),np.array([4,3]),10)

    def test_stock_flow_and_lost_sales(self):
        close,shipped,lost=fulfil(np.array([3.,10.]),np.array([8.,4.]))
        np.testing.assert_array_equal(close,[0,6]);np.testing.assert_array_equal(shipped,[3,4])
        np.testing.assert_array_equal(lost,[5,0])

    def test_lead_time_estimator_excludes_future_receipts(self):
        p=pd.DataFrame({'Id':['x']*6,'Supplier':['s']*6,'Date':pd.to_datetime(['2020-01-01']*6),
            'DeliveryDate':pd.to_datetime(['2020-01-05']*5+['2020-03-01']), 'lead_days':[4]*5+[60]})
        items=pd.DataFrame({'Supplier':['s'],'SupplierLeadTime':[10]},index=['x'])
        pools,source=lead_pools(p,items,pd.Timestamp('2020-02-01'))
        np.testing.assert_array_equal(pools[0],[4]*5);self.assertEqual(source,['SKU receipts'])

    def test_forecast_excludes_future(self):
        y=np.arange(200.).reshape(100,2);expected=forecast(y[:80],'Mean 8w')
        y[80:]=999999
        np.testing.assert_array_equal(expected,forecast(y[:80],'Mean 8w'))

    def test_bundle_expansion_preserves_component_requirements(self):
        orders=pd.DataFrame({'Id':['kit','a'],'Date':['2020-01-01']*2,'Quantity':[3,1]})
        bom=pd.DataFrame({'Bundle':['kit','kit'],'Part':['a','b'],'Quantity':[2,4]})
        actual=explode_bundles(orders,bom).groupby('Id').Quantity.sum()
        self.assertEqual(actual['a'],7);self.assertEqual(actual['b'],12)

    def test_reject_nested_bom(self):
        orders=pd.DataFrame({'Id':['kit'],'Date':['2020-01-01'],'Quantity':[3]})
        bom=pd.DataFrame({'Bundle':['kit'],'Part':['kit'],'Quantity':[1]})
        with self.assertRaises(ValueError):explode_bundles(orders,bom)

    def test_simulation_receipts_arrive_after_lead_time(self):
        from run_project import simulate
        items=pd.DataFrame({'BuyPrice':[1.],'SellPrice':[2.],'MOQ':[1],
                            'training_sales_value_usd':[100.]},index=['x'])
        dates=pd.date_range('2020-01-06',periods=14)
        weeks=[{'date':dates[0],'t':0,'samples':np.array([[10.]]),'horizons':np.array([9.])},
               {'date':dates[7],'t':7,'samples':np.array([[10.]]),'horizons':np.array([9.])}]
        cfg={'evaluation_start':'2020-01-06','evaluation_end':'2020-01-19',
             'base_budget':100,'seeds':[11],'annual_holding_rate':.25}
        m,orders,trace=simulate(items,dates,np.ones((14,1)),weeks,[np.array([2])],
                               np.zeros(1),100,0,11,'ABC order-up-to',cfg)
        self.assertEqual(trace[0]['fulfilled_units'],0)
        self.assertEqual(trace[1]['fulfilled_units'],0)
        self.assertEqual(trace[2]['fulfilled_units'],1)
        self.assertEqual(trace[2]['receipt_units'],10)
        self.assertEqual(m['lost_units'],2)

class TimeSeriesForecastTests(unittest.TestCase):
    @staticmethod
    def _demand(days=420,skus=3,seed=0):
        rng=np.random.default_rng(seed)
        t=np.arange(days)[:,None]
        return rng.poisson(5+3*np.sin(2*np.pi*t/365)+np.arange(skus),size=(days,skus)).astype(float)

    def test_all_methods_return_finite_nonnegative_daily_rates(self):
        from core import ALL_METHODS
        y=self._demand(days=420)
        for m in ALL_METHODS:
            r=forecast(y,m)
            self.assertEqual(r.shape,(3,),m);self.assertTrue(np.isfinite(r).all(),m);self.assertTrue((r>=0).all(),m)

    def test_new_methods_ignore_future_values(self):
        from core import TS_METHODS
        y=self._demand(days=420)
        for m in TS_METHODS:
            before=forecast(y[:400],m);z=y.copy();z[400:]=999999
            np.testing.assert_array_equal(before,forecast(z[:400],m),m)

    def test_zero_and_short_history_fall_back_safely(self):
        from core import TS_METHODS
        y=np.zeros((60,2));y[:,1]=np.arange(60)%3
        for m in TS_METHODS:
            r=forecast(y,m);self.assertTrue(np.isfinite(r).all(),m);self.assertEqual(r[0],0.0,m)

    def test_croston_sba_recovers_intermittent_rate(self):
        from core import _croston_sba
        y=np.zeros((700,1));y[::7*4]=8   # 8 units every 4 weeks = 2/week = 0.2857/day
        np.testing.assert_allclose(_croston_sba(y)[0],8/4/7*0.95,rtol=0.25)

    def test_seasonal_naive_uses_same_weeks_last_year(self):
        from core import _seasonal_naive
        y=np.ones((400,1));y[400-364:400-364+28]=7.0   # weeks one year before the forecast origin
        self.assertAlmostEqual(_seasonal_naive(y)[0],7.0)

if __name__=='__main__':unittest.main()
