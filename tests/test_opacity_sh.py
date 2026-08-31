import math
import os
import sys
import tempfile
import unittest

import numpy as np
import torch
from plyfile import PlyData, PlyElement
from torch import nn

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

from scene.gaussian_model import GaussianModel
from utils.general_utils import inverse_sigmoid
from utils.sh_utils import C0, eval_sh


def make_model(point_count=8, degree=3, device="cpu"):
    model = GaussianModel(degree)
    coeff_count = (degree + 1) ** 2
    model.active_sh_degree = degree
    model._xyz = nn.Parameter(torch.randn(point_count, 3, device=device))
    model._features_dc = nn.Parameter(torch.randn(point_count, 1, 3, device=device))
    model._features_rest = nn.Parameter(torch.randn(point_count, coeff_count - 1, 3, device=device))
    model._opacity_dc = nn.Parameter(torch.randn(point_count, 1, 1, device=device))
    model._opacity_rest = nn.Parameter(torch.randn(point_count, coeff_count - 1, 1, device=device))
    model._scaling = nn.Parameter(torch.randn(point_count, 3, device=device))
    model._rotation = nn.Parameter(torch.randn(point_count, 4, device=device))
    return model


def write_legacy_ply(path, point_count=3, degree=3):
    properties = ["x", "y", "z", "nx", "ny", "nz"]
    properties += [f"f_dc_{index}" for index in range(3)]
    properties += [f"f_rest_{index}" for index in range(3 * ((degree + 1) ** 2 - 1))]
    properties += ["opacity"]
    properties += [f"scale_{index}" for index in range(3)]
    properties += [f"rot_{index}" for index in range(4)]
    values = np.zeros(point_count, dtype=[(name, "f4") for name in properties])
    values["opacity"] = np.linspace(-2.0, 2.0, point_count, dtype=np.float32)
    values["rot_0"] = 1.0
    PlyData([PlyElement.describe(values, "vertex")]).write(path)
    return torch.from_numpy(values["opacity"].copy()).unsqueeze(-1)


class OpacitySHTest(unittest.TestCase):
    def test_dc_initialization_represents_point_one(self):
        dc = inverse_sigmoid(torch.tensor([[0.1]])) / C0
        opacity = torch.sigmoid(eval_sh(0, dc.unsqueeze(-1).transpose(1, 2), torch.tensor([[0.0, 0.0, 1.0]])))
        torch.testing.assert_close(opacity, torch.tensor([[0.1]]), atol=1e-7, rtol=1e-6)

    def test_upper_bound_contains_random_direction_samples(self):
        torch.manual_seed(7)
        model = make_model()
        directions = torch.randn(4096, 3)
        directions /= directions.norm(dim=1, keepdim=True)
        coefficients = model.get_opacity_features.transpose(1, 2)
        sampled_logits = eval_sh(
            model.active_sh_degree,
            coefficients[:, None, :, :],
            directions[None, :, :],
        )
        sampled_max = torch.sigmoid(sampled_logits).amax(dim=1)
        self.assertTrue(torch.all(sampled_max <= model.get_opacity_upper_bound + 1e-6))

    def test_reset_caps_all_direction_upper_bounds_without_optimizer_state(self):
        torch.manual_seed(11)
        model = make_model()
        old_rest = model._opacity_rest.detach().clone()
        model.optimizer = torch.optim.Adam([
            {"params": [model._opacity_dc], "name": "opacity_dc"},
        ])

        model.reset_opacity()

        self.assertLessEqual(model.get_opacity_upper_bound.max().item(), 0.010001)
        torch.testing.assert_close(model._opacity_rest, old_rest)

    @unittest.skipUnless(torch.cuda.is_available(), "load_ply currently targets CUDA")
    def test_legacy_ply_loads_as_scalar_opacity(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = os.path.join(temporary_directory, "legacy.ply")
            legacy_logits = write_legacy_ply(path)
            model = GaussianModel(3)

            model.load_ply(path)

            self.assertFalse(model.uses_opacity_sh)
            torch.testing.assert_close(model.get_opacity.cpu(), torch.sigmoid(legacy_logits))
            self.assertEqual(tuple(model._opacity_rest.shape), (3, 15, 1))
            self.assertEqual(torch.count_nonzero(model._opacity_rest).item(), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "load_ply currently targets CUDA")
    def test_opacity_sh_ply_round_trip(self):
        torch.manual_seed(17)
        source = make_model(device="cuda")
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = os.path.join(temporary_directory, "opacity_sh.ply")
            source.save_ply(path)
            restored = GaussianModel(3)

            restored.load_ply(path)

            self.assertTrue(restored.uses_opacity_sh)
            torch.testing.assert_close(restored._opacity_dc, source._opacity_dc)
            torch.testing.assert_close(restored._opacity_rest, source._opacity_rest)


if __name__ == "__main__":
    unittest.main()
