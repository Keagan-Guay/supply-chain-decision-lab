import hashlib,json,tempfile,unittest
from pathlib import Path
import numpy as np
from timed_planning import check_order
from project import verify_saved_runs

class ReleaseTests(unittest.TestCase):
    def test_invalid_cash_inputs_cannot_silently_pass(self):
        cases=[([1],[np.nan],[1],10,0),([1],[0],[1],10,0),([1],[1],[1],np.nan,0),
            ([1000000.1],[1],[1],2000000,0),([1],[1],[1.5],10,0),([1],[1],[1],10,-1)]
        for args in cases:
            with self.subTest(args=args),self.assertRaises(ValueError):check_order(*args)
    def test_invalid_shape_rejected(self):
        with self.assertRaises(ValueError):check_order([1,2],[1],[1],10,0)
    def test_output_integrity_checks_and_portable_run_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/'decision_runs'/'example';run.mkdir(parents=True)
            (run/'data.csv').write_text('value\n1\n')
            digest=hashlib.sha256((run/'data.csv').read_bytes()).hexdigest()
            (run/'manifest.json').write_text(json.dumps({'status':'passed','files':{'data.csv':{'sha256':digest}}}))
            (run.parent/'latest.json').write_text(json.dumps({'run_id':'example','directory':'C:/not-this-computer/example'}))
            self.assertEqual(verify_saved_runs(root),[('decision_runs','example',1)])
            (run/'data.csv').write_text('changed')
            with self.assertRaises(ValueError):verify_saved_runs(root)
    def test_failed_run_not_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/'decision_runs'/'example';run.mkdir(parents=True)
            (run/'manifest.json').write_text(json.dumps({'status':'failed'}))
            (run.parent/'latest.json').write_text(json.dumps({'run_id':'example'}))
            with self.assertRaises(ValueError):verify_saved_runs(root)

if __name__=='__main__':unittest.main()
