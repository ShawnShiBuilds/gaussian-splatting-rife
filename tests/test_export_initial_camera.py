import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.export_initial_camera import export_initial_camera


class TestExportInitialCamera(unittest.TestCase):
    def test_exports_first_training_view(self):
        camera = {
            "id": 7,
            "img_name": "first.jpg",
            "width": 1000,
            "height": 800,
            "position": [1.0, 2.0, 3.0],
            "rotation": np.eye(3).tolist(),
            "fx": 500.0,
            "fy": 400.0,
        }
        with tempfile.TemporaryDirectory() as temporary:
            model_dir = Path(temporary)
            output_dir = model_dir / "camera"
            (model_dir / "cameras.json").write_text(
                json.dumps([camera]), encoding="utf-8"
            )
            (model_dir / "cfg_args").write_text(
                "Namespace(source_path='missing', images='images', resolution=2, eval=False)",
                encoding="utf-8",
            )

            summary = export_initial_camera(model_dir, output_dir)
            intrinsic = (output_dir / "initial_camera_intrinsic.txt").read_text(
                encoding="utf-8"
            ).strip()
            extrinsic = json.loads(
                (output_dir / "initial_camera_extrinsic.json").read_text(encoding="utf-8")
            )["cameras"][0]

            self.assertEqual(summary["image_name"], "first.jpg")
            self.assertEqual(summary["effective_width"], 500)
            self.assertEqual(summary["effective_height"], 400)
            self.assertEqual(
                intrinsic,
                "7 PINHOLE 500 400 250.0000000000 200.0000000000 250.0000000000 200.0000000000",
            )
            np.testing.assert_allclose(extrinsic["position"], [-1.0, -2.0, -3.0])
            np.testing.assert_allclose(extrinsic["rotation"], np.eye(3))


if __name__ == "__main__":
    unittest.main()
