import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.morton_blocks import GaussianBlock
from tools.interactive_block_viewer import (
    BOX_EDGES,
    CameraState,
    aabb_corner_array,
    effective_camera_size,
    parse_selection,
)


class TestSelection(unittest.TestCase):
    def test_all_and_empty_return_none(self):
        self.assertIsNone(parse_selection("all", 4))
        self.assertIsNone(parse_selection("  ", 4))

    def test_ranges_and_single_indices(self):
        self.assertEqual(parse_selection("0,2-3", 4), [0, 2, 3])
        self.assertEqual(parse_selection("2,0,2", 4), [0, 2])

    def test_invalid_tokens_and_ranges(self):
        for value in ("4", "0-4", "a", "3-1"):
            with self.assertRaisesRegex(ValueError, "range|selection|block"):
                parse_selection(value, 4)


class TestCameraState(unittest.TestCase):
    def test_from_camera_json_builds_lookat_state(self):
        entry = {
            "position": [1.0, 1.0, 1.0],
            "rotation": np.eye(3).tolist(),
        }
        state = CameraState.from_camera_json(entry, np.asarray([1.0, 1.0, 3.0]))
        self.assertTrue(math.isclose(state.distance, 2.0, rel_tol=1e-9))
        np.testing.assert_allclose(state.forward(), [0.0, 0.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(state.position(), [1.0, 1.0, 1.0], atol=1e-12)

    def test_world_view_maps_camera_basis(self):
        state = CameraState(
            target=np.asarray([0.0, 0.0, 1.0]),
            yaw=0.0,
            pitch=0.0,
            distance=1.0,
        )
        transform = state.world_view()
        np.testing.assert_allclose(transform[:3, :3], np.eye(3), atol=1e-12)
        np.testing.assert_allclose(transform[:3, 3], [0.0, 0.0, 0.0], atol=1e-12)
        homogeneous = np.asarray([0.0, 0.0, 1.0, 1.0]) @ transform
        np.testing.assert_allclose(homogeneous[:3], [0.0, 0.0, 1.0], atol=1e-12)

    def test_move_translates_forward_and_left(self):
        state = CameraState(
            target=np.asarray([0.0, 0.0, 0.0]),
            yaw=0.0,
            pitch=0.0,
            distance=1.0,
        )
        state.move(2.0, 0.0)
        np.testing.assert_allclose(state.target, [0.0, 0.0, 2.0], atol=1e-12)
        state.move(0.0, -3.0)
        np.testing.assert_allclose(state.target, [-3.0, 0.0, 2.0], atol=1e-12)


class TestAabbWireframe(unittest.TestCase):
    def test_corner_order_is_binary_xyz(self):
        block = GaussianBlock(
            index=0,
            begin=0,
            end=1,
            aabb_min=(0.0, 0.0, 0.0),
            aabb_max=(1.0, 2.0, 3.0),
        )
        corners = aabb_corner_array([block])[0]
        expected = np.asarray(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [1.0, 2.0, 0.0],
                [0.0, 0.0, 3.0],
                [1.0, 0.0, 3.0],
                [0.0, 2.0, 3.0],
                [1.0, 2.0, 3.0],
            ]
        )
        np.testing.assert_allclose(corners, expected, atol=0.0)

    def test_box_edges_are_the_twelve_cube_edges(self):
        self.assertEqual(len(BOX_EDGES), 12)
        self.assertEqual(len(set(BOX_EDGES)), 12)
        expected = {
            (first, second)
            for first in range(8)
            for second in range(first + 1, 8)
            if bin(first ^ second).count("1") == 1
        }
        actual = {
            tuple(sorted(edge))
            for edge in BOX_EDGES
        }
        self.assertEqual(actual, expected)

class TestEffectiveSize(unittest.TestCase):
    def test_training_resolution_rule(self):
        entry = {"width": 4946, "height": 3286}
        self.assertEqual(effective_camera_size(entry, -1), (1600, 1063))
        self.assertEqual(effective_camera_size(entry, 1600), (1600, 1063))
        self.assertEqual(effective_camera_size(entry, 4), (1236, 822))


if __name__ == "__main__":
    unittest.main()
