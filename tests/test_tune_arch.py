import pathlib
import sys
import unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"tools"))
from tune_arch import recommend

class TuningTests(unittest.TestCase):
    def test_confirmed_winner(self):
        identity={"device_uuid":"a","driver_uuid":"b"}
        a=(identity,"gpu",{0:3.0,2:2.0,4:2.2})
        b=(identity,"gpu",{0:3.1,2:2.1,4:1.9})
        self.assertEqual(recommend(a,b)[0],2)
    def test_regression_fallback(self):
        a=({},"gpu",{0:3.0,2:2.0})
        b=({},"gpu",{0:3.0,2:3.1})
        self.assertEqual(recommend(a,b)[0],0)
    def test_identity_and_scope(self):
        a=({"driver_uuid":"a"},"gpu",{0:3.0,2:2.0})
        for b in (({"driver_uuid":"b"},"gpu",{0:3.0,2:2.0}),
                  (a[0],"submit",a[2]),(a[0],"gpu",{0:3.0})):
            with self.assertRaises(ValueError):recommend(a,b)
if __name__=="__main__":unittest.main()
