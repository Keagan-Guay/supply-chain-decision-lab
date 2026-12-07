import itertools
import unittest
import numpy as np
import pandas as pd
from timed_planning import (recoverable_shortages, expected_inbound, block_paths,
                            optimise_costed, greedy_costed, check_order)

class TimingTests(unittest.TestCase):
    def test_late_receipt_cannot_repair_earlier_lost_sales(self):
        paths=np.ones((1,10,1))*2
        recoverable,early=recoverable_shortages(paths,np.array([0.]),[(5,0,20)],np.array([[2]]))
        self.assertEqual(early[0,0],4)
        self.assertEqual(recoverable[0,0],6)

    def test_compact_shortage_matches_direct_daily_replay(self):
        rng=np.random.default_rng(54)
        for trial in range(100):
            paths=rng.integers(0,8,(1,12,1)).astype(float)
            stock=np.array([float(rng.integers(0,10))])
            arrival=int(rng.integers(1,6))
            schedule=[(3,0,4),(8,0,7)]
            short,_=recoverable_shortages(paths,stock,schedule,np.array([[arrival]]))
            def replay(q):
                hand=stock[0];lost=0
                for day in range(arrival+7):
                    hand+=sum(qty for at,_,qty in schedule if at==day)
                    if day==arrival:hand+=q
                    lost+=max(paths[0,day,0]-hand,0)
                    hand=max(hand-paths[0,day,0],0)
                return lost
            for q in [0,2,7,20]:
                self.assertAlmostEqual(replay(0)-replay(q),min(q,short[0,0]))

    def test_pending_eta_conditions_on_elapsed_time(self):
        day=pd.Timestamp('2020-01-11')
        schedule,overdue=expected_inbound([(0,5,pd.Timestamp('2020-01-01'))],day,[np.array([4,8,12,16])])
        self.assertEqual(schedule,[(4,0,5)])
        self.assertEqual(overdue,0)
        schedule,overdue=expected_inbound([(0,5,pd.Timestamp('2019-12-01'))],day,[np.array([4,8,12,16])])
        self.assertEqual(schedule,[(7,0,5)])
        self.assertEqual(overdue,5)

    def test_blocks_preserve_weekday_shape_and_cross_item_dependence(self):
        week=np.arange(1.,8.)[:,None]*np.array([[1.,3.]])
        past=np.tile(week,(12,1))
        paths,_=block_paths(past,past.mean(axis=0),[np.array([1]),np.array([1])],42)
        np.testing.assert_allclose(paths[:,:7,:],np.tile(week,(24,1,1)))

    def test_costed_optimizer_matches_exhaustive_search(self):
        short=np.array([[2.,8.],[8.,2.],[5.,5.]])
        costs=np.array([2.,3.]);margins=np.array([4.,7.]);moq=np.array([2,3]);fee=4.;budget=25.
        q,_=optimise_costed(short,costs,margins,moq,budget,fee)
        def objective(x):
            return np.maximum(short-x,0).mean(axis=0)@margins+x@costs*(.25*7/365+1e-8)+fee*np.count_nonzero(x)
        candidates=[np.array(x) for x in itertools.product([0]+list(range(2,9)),[0]+list(range(3,9)))
                    if np.array(x)@costs+fee*np.count_nonzero(x)<=budget]
        self.assertAlmostEqual(objective(q),min(map(objective,candidates)),places=6)

    def test_fee_can_make_order_uneconomic(self):
        q,_=optimise_costed(np.array([[2.]]),np.array([1.]),np.array([1.]),np.array([1]),100,10)
        self.assertEqual(q[0],0)

    def test_fee_and_minimum_both_fit_cash_limit(self):
        q=greedy_costed(np.array([8.,8.]),np.array([2.,3.]),np.array([4,3]),15,[0,1],5)
        np.testing.assert_array_equal(q,[5,0])
        self.assertEqual(check_order(q,np.array([2.,3.]),np.array([4,3]),15,5),15)
        q,_=optimise_costed(np.array([[10.]]),np.array([2.]),np.array([5.]),np.array([4]),12,5)
        self.assertEqual(q[0],0)

    def test_zero_cash_returns_zero_order(self):
        q,_=optimise_costed(np.array([[10.]]),np.array([2.]),np.array([5.]),np.array([1]),0,25)
        self.assertEqual(q[0],0)

    def test_simulator_receipt_timing_and_weekly_spend_cap(self):
        from run_v3 import run_one
        items=pd.DataFrame({'BuyPrice':[1.],'SellPrice':[3.],'MOQ':[1],
                            'training_sales_value_usd':[100.]},index=['x'])
        dates=pd.date_range('2020-01-06',periods=14)
        weeks=[{'date':dates[k],'t':k,'paths':np.ones((2,9,1)),
                'leads':np.full((2,1),2),'pools':[np.array([2])]} for k in [0,7]]
        cfg={'evaluation_start':'2020-01-06','evaluation_end':'2020-01-19',
             'base_budget':100,'annual_holding_rate':.25}
        caps={'2020-01-06':5.,'2020-01-13':0.}
        result=run_one(items,np.ones((14,1)),weeks,[np.array([2])],np.zeros(1),100,0,11,1,
                       'ABC-spend-capped optimiser',cfg,caps)
        self.assertEqual(result['trace'][0]['served'],0)
        self.assertEqual(result['trace'][1]['served'],0)
        self.assertEqual(result['trace'][2]['served'],1)
        self.assertEqual(result['decisions'][1]['total_spend_usd'],0)
        for row in result['decisions']:
            self.assertLessEqual(row['total_spend_usd'],caps[row['date']])

if __name__=='__main__':unittest.main()
