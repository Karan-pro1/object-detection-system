import unittest
import numpy as np
from boxes import encode, corners


class TestBoxes(unittest.TestCase):
    def test_round_trip(self):
        t = encode([("dog", 10, 20, 60, 80), ("cat", 180, 0, 200, 10)], 200, 100)
        self.assertEqual(t[..., 0].sum(), 2)
        np.testing.assert_allclose(corners(5, 1, t[5, 1]), [.05,.2,.3,.8], atol=1e-6)

    def test_collision(self):
        t = encode([("car", 0,0,100,100), ("cat", 45,45,55,55)], 100, 100)
        self.assertEqual(t[5,5,3], 1)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            encode([("cat", 9,0,4,10)], 10, 10)
