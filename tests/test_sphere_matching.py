import unittest

import jax.numpy as jnp

from timing import geoslim_call


class SphereMatchingTests(unittest.TestCase):
    def test_rejects_mismatched_point_cloud_shapes(self):
        points = jnp.eye(3)
        for source, target in [
            (points, points[:2]),
            (points[:2], points),
            (points, jnp.eye(4)[:3]),
        ]:
            with self.subTest(source=source.shape, target=target.shape):
                with self.assertRaises(ValueError) as error:
                    geoslim_call("sphere", "sphere_vmf2vmf", source, target, 42, 8)()
                self.assertIn(str(source.shape), str(error.exception))
                self.assertIn(str(target.shape), str(error.exception))

    def test_recovers_permutation_of_unit_vectors(self):
        source = jnp.eye(3)
        target = source[jnp.array([2, 0, 1])]
        match = geoslim_call("sphere", "sphere_vmf2vmf", source, target, 42, 8)
        self.assertEqual(match().tolist(), [1, 2, 0])
