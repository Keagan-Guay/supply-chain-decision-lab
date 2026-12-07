import unittest
import numpy as np
import pandas as pd
from review_orders import validate_review
from run_v3 import run_one

class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.original=pd.DataFrame([dict(date='2017-07-03',sku='a',policy='test',budget_multiplier=.7,seed=11,
            delay_days=0,line_fee_usd=5,recommended_units=5,moq=3,unit_cost_usd=2,weekly_spend_ceiling_usd=20)])
        self.review=self.original.assign(review_status='Approve',approved_units=5,review_reason='Checked stock',
            reviewer='Test fixture',reviewed_at_utc='2026-12-05T00:00:00Z')
    def test_valid_and_original_cost_is_authoritative(self):
        self.review['unit_cost_usd']=0
        self.assertEqual(validate_review(self.original,self.review).reviewed_outlay_usd.sum(),15)
    def test_pending_blocked(self):
        self.review['review_status']='Pending'
        with self.assertRaises(ValueError):validate_review(self.original,self.review)
    def test_overspend_and_moq_blocked(self):
        for qty in [2,8]:
            self.review['review_status']='Adjust';self.review['approved_units']=qty
            with self.assertRaises(ValueError):validate_review(self.original,self.review)
    def test_missing_rows_blocked(self):
        with self.assertRaises(ValueError):validate_review(self.original,self.review.iloc[:0])
    def test_approve_cannot_change_quantity(self):
        self.review['approved_units']=4
        with self.assertRaises(ValueError):validate_review(self.original,self.review)
    def test_missing_source_price_is_not_treated_as_free(self):
        self.original['unit_cost_usd']=np.nan
        with self.assertRaises(ValueError):validate_review(self.original,self.review)

class AuditTests(unittest.TestCase):
    def test_audit_does_not_change_simulation(self):
        items=pd.DataFrame(dict(BuyPrice=[2.],SellPrice=[5.],MOQ=[1],Supplier=['supplier'],training_sales_value_usd=[100.]),index=['a'])
        w={'date':pd.Timestamp('2017-07-03'),'t':0,'pools':[np.array([1])],
           'paths':np.ones((2,8,1))*2,'leads':np.ones((2,1),int),'rate':np.array([2.])}
        config={'evaluation_start':'2017-07-03','evaluation_end':'2017-07-09','annual_holding_rate':.25,'base_budget':30}
        args=(items,np.ones((7,1))*2,[w],[np.array([1])],np.array([2.]),30,0,11,5,'Timing-aware ABC',config)
        normal=run_one(*args);audited=run_one(*args,audit=True)
        self.assertEqual(normal['metric'],audited['metric'])
        self.assertEqual(normal['trace'],audited['trace'])
        self.assertEqual(len(audited['sku_decisions']),1)
        self.assertEqual(len(audited['sku_outcomes']),7)
        self.assertNotIn('actual_arrival',audited['sku_decisions'][0])

if __name__=='__main__':unittest.main()
