import unittest
import numpy as np
import pandas as pd
from unittest.mock import patch
from adaptive_review import AdaptivePlanner
from replay_review import replay,schedules
from run_v3 import run_one

class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.items=pd.DataFrame(dict(BuyPrice=[2.],SellPrice=[5.],MOQ=[1],Supplier=['s'],training_sales_value_usd=[100.]),index=['a'])
        self.w=[dict(date=pd.Timestamp('2017-07-03'),t=0,pools=[np.array([1])],paths=np.ones((2,8,1))*2,
            leads=np.ones((2,1),int),rate=np.array([2.]))]
        self.cfg=dict(evaluation_start='2017-07-03',evaluation_end='2017-07-09',annual_holding_rate=.25,base_budget=30)
        self.args=(self.items,np.ones((7,1))*2,self.w,[np.array([1])],np.array([2.]))
    def test_exact_baseline_and_cancelled_order_effect(self):
        original=run_one(*self.args,30,0,11,5,'Timing-aware ABC',self.cfg,audit=True)
        d=pd.DataFrame(original['sku_decisions']);orders,caps=schedules(d,self.items)
        metric,trace=replay(*self.args,orders,caps,11,0,5,self.cfg)
        for key in metric:self.assertAlmostEqual(metric[key],original['metric'][key])
        changed,_=replay(*self.args,{'2017-07-03':np.array([0])},caps,11,0,5,self.cfg)
        self.assertLess(changed['total_spend_usd'],metric['total_spend_usd'])
        self.assertGreater(changed['lost_units'],metric['lost_units'])
        self.assertEqual(changed['lost_units'],12)
    def test_missing_week_rejected(self):
        with self.assertRaises(ValueError):replay(*self.args,{}, {},11,0,5,self.cfg)
    def test_overspending_rejected(self):
        with self.assertRaises(ValueError):replay(*self.args,{'2017-07-03':np.array([20])},{'2017-07-03':30},11,0,5,self.cfg)
    def test_late_order_cannot_repair_lost_sales(self):
        metric,_=replay(self.items,np.ones((7,1))*2,self.w,[np.array([10])],np.array([0.]),
            {'2017-07-03':np.array([10])},{'2017-07-03':30},11,0,5,self.cfg)
        self.assertEqual(metric['lost_units'],14)
        self.assertEqual(metric['ending_pipeline_usd'],20)

    def test_replanning_starts_after_review_and_cannot_see_actual_arrival(self):
        weeks=[dict(date=pd.Timestamp('2017-07-03')+pd.Timedelta(days=7*k),t=7*k) for k in range(3)]
        config=dict(self.cfg,evaluation_end='2017-07-23')
        orders={str(w['date'].date()):np.array([3]) for w in weeks}
        caps={date:30 for date in orders};seen=[];logs=[]
        def planner(w,stock,pending,ceiling):
            seen.append(w['date'])
            for sku,qty,placed in pending:
                self.assertIsInstance(sku,(int,np.integer))
                self.assertLess(placed,w['date'])
            return np.array([5])
        replay(self.items,np.ones((21,1))*2,weeks,[np.array([10])],np.array([2.]),orders,caps,
            11,0,5,config,planner=planner,replan_after='2017-07-10',decision_log=logs)
        self.assertEqual(seen,[pd.Timestamp('2017-07-17')])
        self.assertEqual([r['quantity'] for r in logs],[3,3,5])

    def test_identical_state_reuses_solution_and_changed_stock_replans(self):
        planner=AdaptivePlanner(self.items,5,.25)
        status=dict(gap=0.,status=0,retried=False)
        with patch('adaptive_review.optimise_costed',return_value=(np.array([4]),status)) as solve:
            first=planner(self.w[0],np.array([2.]),[],30);first[0]=99
            second=planner(self.w[0],np.array([2.]),[],30)
            self.assertEqual(second[0],4)
            self.assertEqual(solve.call_count,1)
            planner(self.w[0],np.array([3.]),[],30)
            self.assertEqual(solve.call_count,2)

if __name__=='__main__':unittest.main()
