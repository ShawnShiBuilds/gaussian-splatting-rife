import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.analyze_morton_block_overlap import (
    CenterBlock,
    block_volumes,
    build_center_blocks,
    overlap_statistics,
    parse_block_sizes,
)


class TestParsing(unittest.TestCase):
    def test_default_power_range_is_supported(self):
        sizes = [2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576, 2097152]
        self.assertEqual(parse_block_sizes(sizes, 3_000_000), sizes)

    def test_invalid_sizes_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "block sizes"):
            parse_block_sizes([0, 100], 10)
        with self.assertRaisesRegex(ValueError, "block sizes"):
            parse_block_sizes([11], 10)

    def test_empty_selection_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            parse_block_sizes([], 10)


class TestCenterBlocks(unittest.TestCase):
    def test_blocks_cover_all_gaussians_and_use_center_bounds(self):
        positions = np.asarray(
            [
                [2.0, 2.0, 2.0],
                [0.0, 0.0, 0.0],
                [2.1, 2.0, 2.0],
                [2.2, 2.0, 2.0],
            ]
        )
        blocks, report = build_center_blocks(positions, block_size=2, bits=2)
        self.assertEqual([block.count for block in blocks], [2, 2])
        self.assertEqual(blocks[0].begin, 0)
        self.assertEqual(blocks[0].end, 2)
        self.assertEqual(blocks[1].begin, 2)
        self.assertEqual(blocks[1].end, 4)
        self.assertEqual(report["gaussians"], 4)
        np.testing.assert_allclose(blocks[0].lower, [0.0, 0.0, 0.0])
        np.testing.assert_allclose(blocks[0].upper, [2.0, 2.0, 2.0])
        np.testing.assert_allclose(blocks[1].lower, [2.1, 2.0, 2.0])
        np.testing.assert_allclose(blocks[1].upper, [2.2, 2.0, 2.0])

    def test_zero_volume_blocks_are_reported(self):
        positions = np.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        blocks, _ = build_center_blocks(positions, block_size=1, bits=2)
        stats = overlap_statistics(blocks)
        self.assertEqual(stats["zero_volume_block_count"], 2)


class TestOverlap(unittest.TestCase):
    def test_disjoint_blocks_do_not_overlap(self):
        blocks = [
            CenterBlock(0, 0, 1, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
            CenterBlock(1, 1, 2, (2.0, 2.0, 2.0), (3.0, 3.0, 3.0)),
        ]
        stats = overlap_statistics(blocks)
        self.assertEqual(stats["overlapping_pair_count"], 0)
        self.assertEqual(stats["overlapping_block_count"], 0)
        self.assertEqual(stats["pairwise_overlap_volume"], 0.0)
        self.assertEqual(stats["max_pair_overlap_ratio"], 0.0)
        self.assertIsNone(stats["strongest_pair"])

    def test_partial_overlap_counts_once_per_pair(self):
        blocks = [
            CenterBlock(0, 0, 1, (0.0, 0.0, 0.0), (2.0, 2.0, 2.0)),
            CenterBlock(1, 1, 2, (1.0, 1.0, 1.0), (3.0, 3.0, 3.0)),
        ]
        stats = overlap_statistics(blocks)
        self.assertEqual(stats["overlapping_pair_count"], 1)
        self.assertEqual(stats["overlapping_block_count"], 2)
        self.assertEqual(stats["mean_overlap_partner_count"], 1.0)
        self.assertEqual(stats["pairwise_overlap_volume"], 1.0)
        self.assertAlmostEqual(stats["pairwise_overlap_volume_ratio"], 1.0 / 16.0)
        self.assertEqual(stats["strongest_pair"], (0, 1))

    def test_degenerate_touching_boxes_do_not_count(self):
        blocks = [
            CenterBlock(0, 0, 1, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
            CenterBlock(1, 1, 2, (1.0, 1.0, 1.0), (2.0, 2.0, 2.0)),
        ]
        stats = overlap_statistics(blocks)
        self.assertEqual(stats["overlapping_pair_count"], 0)

    def test_block_volumes(self):
        blocks = [
            CenterBlock(0, 0, 1, (0.0, 0.0, 0.0), (2.0, 3.0, 4.0)),
        ]
        np.testing.assert_allclose(block_volumes(blocks), [24.0])


if __name__ == "__main__":
    unittest.main()
