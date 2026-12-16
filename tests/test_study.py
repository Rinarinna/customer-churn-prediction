import unittest
from study import study as s


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = s.run()

    def test_seed(self):
        import numpy as np
        for a, b in zip(s.generate(100), s.generate(100)):
            np.testing.assert_array_equal(a, b)

    def test_top_half(self):
        import numpy as np
        r = s.campaign(np.array([1, 0, 1, 0]), np.array([.9, .1, .7, .3]), .5)
        self.assertEqual((r['lift'], r['scenario_net']), (2, 26))

    def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            s.campaign(*s.generate(50), fraction=0)

    def test_full_population(self):
        self.assertEqual(self.rows[-1]['lift'], 1)
        self.assertEqual(self.rows[-1]['recall'], 1)
