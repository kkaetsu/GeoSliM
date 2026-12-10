import unittest

import numpy as np

from rw_matching import timed_walk


class TimedWalkTests(unittest.TestCase):
    def test_rejects_mismatched_point_cloud_shapes(self):
        source = np.zeros((4, 2), dtype=np.float32)
        for target_shape in [(3, 2), (5, 2), (4, 3)]:
            with self.subTest(target_shape=target_shape):
                target = np.zeros(target_shape, dtype=np.float32)
                with self.assertRaises(ValueError):
                    timed_walk(source, target, seed=42, count=8)
