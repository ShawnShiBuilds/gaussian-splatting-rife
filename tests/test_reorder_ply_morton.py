import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.reorder_ply_morton import main, morton_order, reorder_ply_file, spread_bits


class TestMortonOrder(unittest.TestCase):
    def test_spread_bits(self):
        actual = spread_bits(np.array([0, 1, 2]), 3)
        np.testing.assert_array_equal(actual, np.array([0, 1, 8], dtype=np.uint64))

    def test_order_and_report(self):
        points = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        order, report = morton_order(points, bits=1)
        np.testing.assert_array_equal(order, np.array([0, 1, 2, 3]))
        self.assertEqual(report["points"], 4)
        self.assertEqual(report["bits"], 1)
        self.assertEqual(report["bbox_min"], [0.0, 0.0, 0.0])
        self.assertEqual(report["bbox_max"], [1.0, 1.0, 1.0])

    def test_stable_tie_breaking(self):
        points = np.zeros((3, 3), dtype=np.float32)
        order, report = morton_order(points, bits=2)
        np.testing.assert_array_equal(order, np.array([0, 1, 2]))
        self.assertEqual(report["unique_codes"], 1)

    def test_rejects_non_finite(self):
        points = np.array([[0.0, 0.0, np.nan]])
        with self.assertRaisesRegex(ValueError, "NaN or infinity"):
            morton_order(points)


class TestPlyReordering(unittest.TestCase):
    def test_reorder_preserves_all_properties(self):
        points = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
        source = np.empty(4, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("opacity", "f4")])
        source["x"] = points[:, 0]
        source["y"] = points[:, 1]
        source["z"] = points[:, 2]
        source["opacity"] = np.array([0.10, 0.20, 0.30, 0.40], dtype=np.float32)

        with tempfile.TemporaryDirectory() as temporary:
            temporary = Path(temporary)
            input_path = temporary / "source.ply"
            output_path = temporary / "reordered.ply"
            PlyData([PlyElement.describe(source, "vertex")], text=True).write(input_path)

            report = reorder_ply_file(input_path, output_path, bits=1)
            result = PlyData.read(output_path)["vertex"].data

            expected = source[[0, 1, 3, 2]]
            np.testing.assert_array_equal(result, expected)
            self.assertEqual(result.dtype, source.dtype)
            self.assertEqual(report["points"], 4)
            self.assertTrue(output_path.is_file())

    def test_in_place_with_backup_and_cli_report(self):
        points = np.array([[2.0, 2.0, 2.0], [0.0, 0.0, 0.0]], dtype=np.float32)
        source = np.empty(2, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("opacity", "f4")])
        source["x"], source["y"], source["z"] = points.T
        source["opacity"] = np.array([0.7, 0.8], dtype=np.float32)

        with tempfile.TemporaryDirectory() as temporary:
            temporary = Path(temporary)
            input_path = temporary / "source.ply"
            backup_path = temporary / "source.bak"
            report_path = temporary / "report.json"
            PlyData([PlyElement.describe(source, "vertex")], text=True).write(input_path)

            reorder_ply_file(
                input_path,
                in_place=True,
                backup_path=backup_path,
                bits=1,
            )
            reordered = PlyData.read(input_path)["vertex"].data
            np.testing.assert_array_equal(reordered, source[[1, 0]])
            np.testing.assert_array_equal(PlyData.read(backup_path)["vertex"].data, source)

            exit_code = main(
                [
                    str(input_path),
                    "--report",
                    str(report_path),
                    "--bits",
                    "1",
                    "--overwrite",
                    "--quiet",
                ]
            )
            self.assertEqual(exit_code, 0)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["points"], 2)
            self.assertIn("output", report)


if __name__ == "__main__":
    unittest.main()
