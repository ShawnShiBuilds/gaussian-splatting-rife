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
    # Each scheme is checked at its own working point: the per-pixel M3
    # criterion needs a smaller epsilon than the single-rate scheme to reach
    # the same quality floor (see docs/vrs/vrs_test_report.md).
    for scheme, epsilon in (("uniform", 0.05), ("interior", 0.02)):
        result = vrs.synthetic_single_gaussian(device, epsilon=epsilon)

        assert result["visible_gaussians"] == 1
        assert result["tile_gaussian_pairs"] > 0
        assert result["full_pixel_count"] > 0
        assert result["golden_python_mse"] < 1.0e-14

        stats = result["schemes"][scheme]
        assert stats["raw_vrs_sample_count"] < result["full_pixel_count"]
        # An anisotropic Gaussian can legitimately round to 1x2/2x1, i.e.
        # exactly 50% savings; require "at least half", not "more than half".
        assert stats["raw_pixel_saving"] >= 0.5
        assert stats["psnr"] > 40.0
        assert stats["ssim"] > 0.99

        if scheme == "uniform":
            uniform_row = result["rows"]["uniform"][0]
            assert (uniform_row["R_x"], uniform_row["R_y"]) in vrs.RATE_TO_INDEX
            assert uniform_row["pixel_saving"] >= 0.5


def test_formula_uniform_rates_uses_axes_opacity_color():
    # sigma_x = 10, sigma_y = 5, opacity = 0.8, color = 1
    conic = torch.tensor(
        [[0.01, 0.0, 0.04, 0.8]],
        dtype=torch.float32,
    )
    colors = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float32)

    rx, ry = vrs.formula_uniform_rates(conic, colors, epsilon=0.4)
    assert int(rx.item()) == 4
    assert int(ry.item()) == 2

    rx, ry = vrs.formula_uniform_rates(conic, colors, epsilon=0.02)
    assert int(rx.item()) == 1
    assert int(ry.item()) == 1

    rx, ry = vrs.formula_uniform_rates(conic, colors, epsilon=0.4, formula_mode="axes")
    assert int(rx.item()) == 4
    assert int(ry.item()) == 2


def test_reconstruct_vrs_alpha_primitive_anchors_grid_at_phase():
    # one shading evaluation per coarse block, broadcast to its pixels
    base = torch.arange(36, dtype=torch.float32).view(1, 6, 6)
    rec = vrs.reconstruct_vrs_alpha_primitive(base, 2, 2, 1, 0)
    assert rec.shape == base.shape
    for x in range(6):
        block_x = (x + 1) // 2
        anchor_x = max(0, min(5, block_x * 2 - 1))
        for y in range(6):
            block_y = y // 2
            anchor_y = max(0, min(5, block_y * 2))
            assert rec[0, y, x].item() == base[0, anchor_y, anchor_x].item()

    # rate 1x1 is identity
    rec0 = vrs.reconstruct_vrs_alpha_primitive(base, 1, 1, 0, 0)
    assert torch.equal(rec0, base)

    # 6x6 patch, rate 2x2, phase (1,0): 4 x-blocks x 3 y-blocks = 12 evals
    distinct = torch.unique(rec).numel()
    assert distinct <= 12

    # screen-aligned rule A (interior path): block mean + nearest replicate
    recs = vrs.reconstruct_vrs_alpha(base, 2, 2)
    manual = base.view(1, 3, 2, 3, 2).mean(dim=(2, 4))
    manual = manual.repeat_interleave(2, dim=-1).repeat_interleave(2, dim=-2)
    assert torch.allclose(recs, manual, atol=1e-6)
