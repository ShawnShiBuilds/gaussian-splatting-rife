import unittest
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.morton_blocks import build_morton_blocks, ellipsoid_axis_extents, morton_order


class TestMortonOrder(unittest.TestCase):
    def test_order_is_stable_for_duplicate_codes(self):
        positions = np.asarray(
            [
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [0.0, 0.0, 0.0],
            ]
        )
        order, report = morton_order(positions, bits=2)
        np.testing.assert_array_equal(order, [0, 2, 1])
        self.assertEqual(report["gaussians"], 3)
        self.assertEqual(report["unique_codes"], 2)

    def test_invalid_bits_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "bits"):
            morton_order(np.zeros((1, 3)), bits=0)


class TestEllipsoidExtents(unittest.TestCase):
    def test_identity_rotation(self):
        scales = np.asarray([[1.0, 2.0, 3.0]])
        rotations = np.asarray([[1.0, 0.0, 0.0, 0.0]])
        extents = ellipsoid_axis_extents(scales, rotations)
        np.testing.assert_allclose(extents, [[1.0, 2.0, 3.0]], atol=1e-12)

    def test_ninety_degree_z_rotation(self):
        # A 90-degree z rotation maps the x semi-axis to y and vice versa.
        angle = math.pi / 2.0
        rotations = np.asarray([[math.cos(angle / 2), 0, 0, math.sin(angle / 2)]])
        scales = np.asarray([[1.0, 2.0, 3.0]])
        extents = ellipsoid_axis_extents(scales, rotations)
        np.testing.assert_allclose(extents, [[2.0, 1.0, 3.0]], atol=1e-12)

    def test_shape_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "same number of rows"):
            ellipsoid_axis_extents(np.ones((2, 3)), np.asarray([[1, 0, 0, 0]]))


class TestBuildMortonBlocks(unittest.TestCase):
    def test_blocks_are_contiguous_and_cover_all_gaussians(self):
        positions = np.asarray(
            [
                [2.0, 2.0, 2.0],
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [2.1, 2.0, 2.0],
            ]
        )
        scales = np.full((4, 3), 0.1)
        rotations = np.tile(np.asarray([1.0, 0, 0, 0]), (4, 1))
        blocks, order, report = build_morton_blocks(
            positions, scales, rotations, block_size=2, sigma=3.0, bits=2
        )
        self.assertEqual(len(blocks), 2)
        self.assertEqual([block.count for block in blocks], [2, 2])
        self.assertEqual([block.begin for block in blocks], [0, 2])
        self.assertEqual([block.end for block in blocks], [2, 4])
        self.assertEqual(report["block_count"], 2)
        self.assertEqual(report["block_size"], 2)
        self.assertEqual(np.unique(order).size, 4)

    def test_partial_final_block_and_sigma_aabb(self):
        positions = np.asarray([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [10.0, 10.0, 10.0]])
        scales = np.asarray([[1.0, 0.5, 0.25], [0.1, 0.1, 0.1], [0.1, 0.1, 0.1]])
        rotations = np.tile(np.asarray([1.0, 0, 0, 0]), (3, 1))
        blocks, _, _ = build_morton_blocks(
            positions, scales, rotations, block_size=2, sigma=3.0, bits=4
        )
        self.assertEqual([block.count for block in blocks], [2, 1])
        np.testing.assert_allclose(blocks[0].aabb_min, [-3.0, -1.5, -0.75], atol=1e-12)
        np.testing.assert_allclose(blocks[0].aabb_max, [3.0, 1.5, 0.75], atol=1e-12)
        np.testing.assert_allclose(
            blocks[1].aabb_min, [10.0 - 0.3, 10.0 - 0.3, 10.0 - 0.3], atol=1e-12
        )
        np.testing.assert_allclose(
            blocks[1].aabb_max, [10.0 + 0.3, 10.0 + 0.3, 10.0 + 0.3], atol=1e-12
        )

    def test_invalid_block_size_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "block_size"):
            build_morton_blocks(np.zeros((1, 3)), np.ones((1, 3)), np.ones((1, 4)), block_size=0)


if __name__ == "__main__":
    unittest.main()



