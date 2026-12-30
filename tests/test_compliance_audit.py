import sys
from pathlib import Path
import unittest
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_compliance import audit
def sample():
    return pd.DataFrame({"model":["a"]*4,"domain":["retail"]*4,"task_id":["t1","t1","t2","t2"],
                         "trial":[0,1,0,1],"corrected":[1,1,0,1],"n_writes":[1,2,1,0],"n_unconfirmed_writes":[0,1,1,0]})
class Tests(unittest.TestCase):
    def test_joint(self):
        r=audit(sample(),draws=10)["overall"]
        self.assertEqual(r["outcome_passes"],3)
        self.assertEqual(r["joint_passes"],2)
        self.assertEqual(r["flagged_share_of_passing_writers"],.5)
    def test_duplicate(self):
        a=sample()
        with self.assertRaises(ValueError): audit(pd.concat([a,a]),draws=10)
    def test_bad_counts(self):
        a=sample();a.loc[0,"n_unconfirmed_writes"]=2
        with self.assertRaises(ValueError): audit(a,draws=10)
if __name__=="__main__": unittest.main()
