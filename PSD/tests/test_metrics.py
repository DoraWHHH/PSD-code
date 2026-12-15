import unittest
from scripts.composite import compute


class CompositeTest(unittest.TestCase):
    def test_direction(self):
        def row(error, overlap):
            return {"LaMP_3":{"P":{"MAE":error,"RMSE":error},"F":{"rouge-1":overlap,"rouge-L":overlap}}}
        result = compute({"a":row(0.1,0.9),"b":row(0.5,0.1)})
        self.assertAlmostEqual(result["a"]["Avg. Comp"],1)
        self.assertEqual(result["b"]["Avg. Comp"],0)
