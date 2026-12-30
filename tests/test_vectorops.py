import unittest
from math import sqrt

from cmlibs.maths.vectorops import (distance, distance_squared, magnitude, magnitude_squared,
                                    normalize, normalize_zero, set_magnitude, set_magnitude_zero)


class VectorOpsTestCase(unittest.TestCase):

    def test_magnitude(self):
        v = [1.0, 2.0, -3.0]
        expected_magnitude_squared = 14.0
        expected_magnitude = sqrt(expected_magnitude_squared)

        TOL = 1.0E-14
        self.assertAlmostEqual(magnitude(v), expected_magnitude, delta=TOL)
        self.assertAlmostEqual(magnitude_squared(v), expected_magnitude_squared, delta=TOL)

    def test_zero_vector_helpers_return_independent_lists(self):
        for v in ([0.0, 0.0, 0.0], [0], []):
            for result in (set_magnitude_zero(v, 5.0), normalize_zero(v)):
                self.assertEqual(result, v)
                self.assertIsNot(result, v)

    def test_nonzero_vectors_match_original_operations(self):
        v = [3.0, -4.0]
        self.assertEqual(normalize_zero(v), normalize(v))
        for length in (0.0, 2.5, -3.0):
            self.assertEqual(set_magnitude_zero(v, length), set_magnitude(v, length))

    def test_original_zero_vector_behaviour(self):
        with self.assertRaises(ZeroDivisionError):
            set_magnitude([0.0, 0.0], 1.0)
        with self.assertRaises(ZeroDivisionError):
            normalize([0.0, 0.0])

    def test_distance(self):
        u = [0.5, -0.1, 0.8]
        v = [1.5, -2.1, 3.8]
        expected_distance_squared = 14.0
        expected_distance = sqrt(expected_distance_squared)

        TOL = 1.0E-14
        self.assertAlmostEqual(distance(u, v), expected_distance, delta=TOL)
        self.assertAlmostEqual(distance_squared(u, v), expected_distance_squared, delta=TOL)


if __name__ == "__main__":
    unittest.main()
