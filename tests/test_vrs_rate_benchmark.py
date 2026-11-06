import pytest
import torch

import vrs_rate_benchmark as vrs


def test_unsupported_rate_pairs_are_mapped_conservatively():
    assert vrs.normalize_rate_pair(1, 4) == (1, 2)
    assert vrs.normalize_rate_pair(4, 1) == (2, 1)
    assert vrs.normalize_rate_pair(4, 4) == (4, 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA rasterizer is required")
def test_single_gaussian_vrs_benchmark_matches_golden_and_saves_pixels():
    device = torch.device("cuda:0")
    result = vrs.synthetic_single_gaussian(device, epsilon=0.05)

    assert result["visible_gaussians"] == 1
    assert result["tile_gaussian_pairs"] > 0
    assert result["full_pixel_count"] > 0
    assert result["golden_python_mse"] < 1.0e-14

    for scheme in ("uniform", "interior"):
        stats = result["schemes"][scheme]
        assert stats["raw_vrs_sample_count"] < result["full_pixel_count"]
        assert stats["raw_pixel_saving"] > 0.5
        assert stats["psnr"] > 40.0
        assert stats["ssim"] > 0.99

    uniform_row = result["rows"]["uniform"][0]
    assert (uniform_row["R_x"], uniform_row["R_y"]) in vrs.RATE_TO_INDEX
    assert uniform_row["pixel_saving"] > 0.5
