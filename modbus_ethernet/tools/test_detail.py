"""Run python3 -m tools.test_detail from modbus_ethernet, without camera or NPU."""
import unittest

import numpy as np

from server.model_input import enhance_rgb, train_area


class TestDetail(unittest.TestCase):
    def test_defaults_and_limits(self):
        a = np.ones((4, 4, 3), dtype=np.uint8)
        self.assertIs(enhance_rgb(a), a)
        for mode in ('auto', False, None):
            with self.assertRaises(ValueError):
                enhance_rgb(a, mode)
        for v in (True, -1, 0.5, '100'):
            with self.assertRaises(ValueError):
                train_area(v)
        self.assertEqual(train_area(100), 100)

    def test_interior(self):
        a = np.zeros((9, 11, 3), np.uint8)
        a[1:-1, 1:-1] = [110, 80, 50]
        a[4, 5] = [180, 150, 120]
        original = a.copy()
        b = enhance_rgb(a, 'mild')
        np.testing.assert_array_equal(a, original)
        np.testing.assert_array_equal(b[4, 5], [192, 162, 132])
        np.testing.assert_array_equal(b[:2], original[:2])
        np.testing.assert_array_equal(b[:, :2], original[:, :2])

    def test_color_and_boundary(self):
        a = np.random.default_rng(22).integers(0, 256, (48, 48, 3), dtype=np.uint8)
        a[5, 5] = 0
        a[11, 11] = [1, 1, 1]
        a[12, 12] = [254, 255, 250]
        b = enhance_rgb(a, 'mild')
        self.assertEqual(b.dtype, np.uint8)
        np.testing.assert_array_equal(a.any(axis=2), b.any(axis=2))
        np.testing.assert_array_equal(b[4:7, 4:7], a[4:7, 4:7])
        d = b.astype(np.int16) - a
        self.assertLessEqual(int(np.abs(d).max()), 12)
        np.testing.assert_array_equal(d[:, :, 0], d[:, :, 1])
        np.testing.assert_array_equal(d[:, :, 0], d[:, :, 2])


if __name__ == '__main__':
    unittest.main(verbosity=2)
