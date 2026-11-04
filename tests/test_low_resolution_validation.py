import inspect
import math
import os
import sys
import unittest
from argparse import ArgumentParser

import torch

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

from arguments import PipelineParams
from utils.low_resolution import (
    calculate_psnr,
    classify_result,
    make_camera_args,
    resolve_low_resolution_filter_variance,
    summarize_gaussian_stats,
    super_resolve,
)


class LowResolutionValidationTests(unittest.TestCase):
    def test_filter_variance_scales_with_square_of_downsample_factor(self):
        variance = resolve_low_resolution_filter_variance(0.3, 2.0)
        self.assertAlmostEqual(variance, 0.075, places=8)

    def test_filter_variance_rejects_invalid_values(self):
        with self.assertRaises(ValueError):
            resolve_low_resolution_filter_variance(0.0, 2.0)
        with self.assertRaises(ValueError):
            resolve_low_resolution_filter_variance(0.3, 1.0)

    def test_camera_args_do_not_mutate_dataset(self):
        dataset = type("Dataset", (), {"resolution": 2, "data_device": "cuda"})()
        args = make_camera_args(dataset, 1080, "cpu")
        self.assertEqual(args.resolution, 1080)
        self.assertEqual(args.data_device, "cpu")
        self.assertEqual(dataset.resolution, 2)
        self.assertEqual(dataset.data_device, "cuda")

    def test_psnr_matches_manual_calculation(self):
        prediction = torch.tensor([0.0, 1.0])
        reference = torch.tensor([0.1, 0.9])
        expected = -10.0 * math.log10(torch.mean((prediction - reference) ** 2).item())
        self.assertAlmostEqual(calculate_psnr(prediction, reference), expected, places=7)

    def test_super_resolve_returns_requested_shape(self):
        image = torch.rand(3, 8, 6)
        result = super_resolve(image, (16, 12), mode="bilinear")
        self.assertEqual(tuple(result.shape), (3, 16, 12))

    def test_gaussian_stats_report_coverage_and_subpixel_counts(self):
        reference = torch.tensor([2, 1, 0, 5], dtype=torch.int32)
        direct = torch.tensor([2, 1, 0, 5], dtype=torch.int32)
        corrected = torch.tensor([0, 1, 0, 4], dtype=torch.int32)

        stats = summarize_gaussian_stats(reference, direct, corrected)

        self.assertEqual(stats["total_gaussians"], 4)
        self.assertEqual(stats["reference_contributing"], 3)
        self.assertEqual(stats["direct_contributing"], 3)
        self.assertEqual(stats["corrected_contributing"], 2)
        self.assertEqual(stats["direct_coverage_loss_count"], 0)
        self.assertEqual(stats["corrected_coverage_loss_count"], 1)
        self.assertEqual(stats["corrected_subpixel_count"], 1)
        self.assertAlmostEqual(stats["corrected_coverage_loss_rate"], 1 / 3, places=8)
        self.assertAlmostEqual(stats["corrected_subpixel_rate"], 1 / 3, places=8)

    def test_result_classifier_distinguishes_loss_and_covariance_mismatch(self):
        loss_stats = {
            "corrected_coverage_loss_rate": 0.2,
            "direct_coverage_loss_rate": 0.0,
        }
        mismatch_stats = {
            "corrected_coverage_loss_rate": 0.0,
            "direct_coverage_loss_rate": 0.0,
        }
        self.assertEqual(classify_result(-0.2, loss_stats), "possible_discrete_gaussian_loss")
        self.assertEqual(classify_result(-0.2, mismatch_stats), "possible_covariance_correction_mismatch")
        self.assertEqual(classify_result(0.1, loss_stats), "corrected_render_improves")

    def test_pipeline_exposes_raster_filter_variance(self):
        parser = ArgumentParser()
        parameters = PipelineParams(parser)
        args = parser.parse_args(["--raster_filter_variance", "0.075"])
        pipeline = parameters.extract(args)
        self.assertEqual(pipeline.raster_filter_variance, 0.075)

    def test_render_wires_filter_variance_antialiasing_and_alpha_threshold(self):
        from gaussian_renderer import render

        source = inspect.getsource(render)
        self.assertIn("antialiasing=pipe.antialiasing", source)
        self.assertIn("filter_variance=pipe.raster_filter_variance", source)
        self.assertIn("alpha_threshold=pipe.raster_alpha_threshold", source)
        self.assertIn("coverage_floor=pipe.coverage_floor", source)

    def test_pipeline_exposes_raster_alpha_threshold_and_coverage_floor(self):
        parser = ArgumentParser()
        parameters = PipelineParams(parser)
        args = parser.parse_args([
            "--raster_alpha_threshold", "0.0009765625",
            "--coverage_floor",
        ])
        pipeline = parameters.extract(args)
        self.assertAlmostEqual(pipeline.raster_alpha_threshold, 1.0 / 1024.0, places=12)
        self.assertTrue(pipeline.coverage_floor)


if __name__ == "__main__":
    unittest.main()
