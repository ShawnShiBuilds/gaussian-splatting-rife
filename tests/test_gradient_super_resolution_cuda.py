import math
import unittest

try:
    import torch
    from diff_gaussian_rasterization import (
        GaussianRasterizationSettings,
        GaussianRasterizer,
        hermite_super_resolution,
    )
except (ImportError, OSError):
    torch = None
    GaussianRasterizationSettings = None
    GaussianRasterizer = None
    hermite_super_resolution = None

from tests.test_gradient_super_resolution_reference import reconstruct, sample_grid


CUDA_AVAILABLE = (
    torch is not None
    and hermite_super_resolution is not None
    and torch.cuda.is_available()
)


@unittest.skipUnless(CUDA_AVAILABLE, "PyTorch CUDA rasterizer extension is not available")
class HermiteCudaTests(unittest.TestCase):
    @staticmethod
    def function(x, y):
        return 0.5 + 0.18 * math.sin(0.31 * x) + 0.14 * math.cos(0.27 * y)

    @staticmethod
    def derivative_x(x, y):
        return 0.18 * 0.31 * math.cos(0.31 * x)

    @staticmethod
    def derivative_y(x, y):
        return -0.14 * 0.27 * math.sin(0.27 * y)

    def test_cuda_matches_reference(self):
        width, height = 9, 7
        values, dx, dy = sample_grid(
            self.function, self.derivative_x, self.derivative_y, width, height
        )
        color = torch.tensor([values, values, values], dtype=torch.float32, device="cuda")
        gradient = torch.tensor([dx, dx, dx, dy, dy, dy], dtype=torch.float32, device="cuda")
        opacity = torch.ones((1, height, width), dtype=torch.float32, device="cuda")
        invdepth = torch.ones_like(opacity)

        for scale in (2, 4):
            with self.subTest(scale=scale):
                output = hermite_super_resolution(
                    color, gradient, invdepth, opacity, scale=scale
                )
                expected = []
                for yh in range(height * scale):
                    row = []
                    for xh in range(width * scale):
                        x = (xh + 0.5) / scale - 0.5
                        y = (yh + 0.5) / scale - 0.5
                        row.append(reconstruct(values, dx, dy, x, y, True))
                    expected.append(row)
                expected = torch.tensor(
                    [expected, expected, expected],
                    dtype=torch.float32,
                    device="cuda",
                )
                torch.testing.assert_close(
                    output, expected, rtol=2.0e-5, atol=2.0e-6
                )

    def test_constant_is_preserved(self):
        height, width = 5, 6
        color = torch.full((3, height, width), 0.37, device="cuda")
        gradient = torch.zeros((6, height, width), device="cuda")
        opacity = torch.ones((1, height, width), device="cuda")
        output = hermite_super_resolution(color, gradient, opacity, opacity, scale=2)
        self.assertEqual(tuple(output.shape), (3, height * 2, width * 2))
        torch.testing.assert_close(output, torch.full_like(output, 0.37), rtol=0.0, atol=1.0e-7)

    def test_depth_edge_does_not_mix_surfaces(self):
        color = torch.tensor(
            [
                [[1.0, 0.0], [1.0, 0.0]],
                [[0.0, 0.0], [0.0, 0.0]],
                [[0.0, 1.0], [0.0, 1.0]],
            ],
            dtype=torch.float32,
            device="cuda",
        )
        gradient = torch.zeros((6, 2, 2), dtype=torch.float32, device="cuda")
        opacity = torch.ones((1, 2, 2), dtype=torch.float32, device="cuda")
        invdepth = torch.tensor([[[1.0, 2.0], [1.0, 2.0]]], device="cuda")
        output = hermite_super_resolution(color, gradient, invdepth, opacity, scale=4)
        left = output[:, :, :4]
        right = output[:, :, 4:]
        torch.testing.assert_close(left[0], torch.ones_like(left[0]))
        torch.testing.assert_close(left[2], torch.zeros_like(left[2]))
        torch.testing.assert_close(right[0], torch.zeros_like(right[0]))
        torch.testing.assert_close(right[2], torch.ones_like(right[2]))


@unittest.skipUnless(CUDA_AVAILABLE, "PyTorch CUDA rasterizer extension is not available")
class RasterizerSuperResolutionCudaTests(unittest.TestCase):
    width = 32
    height = 24

    @classmethod
    def setUpClass(cls):
        cls.background = torch.tensor([0.07, 0.10, 0.16], device="cuda")
        cls.means = torch.tensor(
            [
                [-0.35, -0.25, 2.0],
                [0.30, -0.10, 2.2],
                [-0.05, 0.35, 2.4],
                [0.45, 0.35, 2.6],
            ],
            device="cuda",
        )
        cls.colors = torch.tensor(
            [
                [0.88, 0.22, 0.12],
                [0.12, 0.78, 0.35],
                [0.20, 0.31, 0.91],
                [0.82, 0.71, 0.18],
            ],
            device="cuda",
        )
        cls.opacities = torch.tensor(
            [[0.72], [0.63], [0.58], [0.48]], device="cuda"
        )
        cls.scales = torch.tensor(
            [
                [0.42, 0.34, 0.24],
                [0.38, 0.46, 0.22],
                [0.48, 0.36, 0.28],
                [0.32, 0.42, 0.25],
            ],
            device="cuda",
        )
        cls.rotations = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0]] * 4, device="cuda"
        )

    @classmethod
    def rasterizer(cls, width=None, height=None, offset_x=0.0, offset_y=0.0):
        width = cls.width if width is None else width
        height = cls.height if height is None else height
        view = torch.eye(4, dtype=torch.float32, device="cuda")
        projection = torch.eye(4, dtype=torch.float32, device="cuda")
        projection[3, 0] = 2.0 * offset_x / width
        projection[3, 1] = 2.0 * offset_y / height
        settings = GaussianRasterizationSettings(
            image_height=height,
            image_width=width,
            tanfovx=1.0,
            tanfovy=0.75,
            bg=cls.background,
            scale_modifier=1.0,
            viewmatrix=view,
            projmatrix=projection,
            sh_degree=0,
            campos=torch.zeros(3, dtype=torch.float32, device="cuda"),
            prefiltered=False,
            debug=False,
            antialiasing=False,
        )
        return GaussianRasterizer(settings)

    @classmethod
    def render_sr(cls, offset_x=0.0, offset_y=0.0):
        return cls.rasterizer(offset_x=offset_x, offset_y=offset_y).forward_sr(
            cls.means,
            cls.opacities,
            colors_precomp=cls.colors,
            scales=cls.scales,
            rotations=cls.rotations,
            scale=4,
        )

    def test_raster_gradient_matches_subpixel_finite_difference(self):
        epsilon = 0.01

        def render_single(offset_x=0.0, offset_y=0.0):
            return self.rasterizer(
                offset_x=offset_x, offset_y=offset_y
            ).forward_sr(
                self.means[:1],
                self.opacities[:1],
                colors_precomp=self.colors[:1],
                scales=self.scales[:1],
                rotations=self.rotations[:1],
                scale=4,
            )

        with torch.inference_mode():
            _, _, _, _, gradient, opacity = render_single()
            plus_x = render_single(offset_x=epsilon)[1]
            minus_x = render_single(offset_x=-epsilon)[1]
            plus_y = render_single(offset_y=epsilon)[1]
            minus_y = render_single(offset_y=-epsilon)[1]

        # Moving the projected scene right is equivalent to sampling the image left.
        numeric_x = -(plus_x - minus_x) / (2.0 * epsilon)
        numeric_y = -(plus_y - minus_y) / (2.0 * epsilon)
        mask = opacity[0] > 0.03
        self.assertTrue(mask.any())
        torch.testing.assert_close(
            gradient[:3, mask], numeric_x[:, mask], rtol=2.0e-2, atol=2.0e-4
        )
        torch.testing.assert_close(
            gradient[3:, mask], numeric_y[:, mask], rtol=2.0e-2, atol=2.0e-4
        )

    def test_end_to_end_sr_improves_over_bilinear(self):
        scale = 4
        with torch.inference_mode():
            super_resolved, lowres, radii, _, gradient, opacity = self.render_sr()
            target, _, _ = self.rasterizer(
                self.width * scale, self.height * scale
            )(
                self.means,
                torch.zeros_like(self.means),
                self.opacities,
                colors_precomp=self.colors,
                scales=self.scales,
                rotations=self.rotations,
            )
            bilinear = torch.nn.functional.interpolate(
                lowres.unsqueeze(0), scale_factor=scale, mode="bilinear",
                align_corners=False
            ).squeeze(0)

        interior = (slice(None), slice(scale, -scale), slice(scale, -scale))
        bilinear_mse = torch.mean((bilinear[interior] - target[interior]) ** 2)
        hermite_mse = torch.mean((super_resolved[interior] - target[interior]) ** 2)
        bilinear_psnr = -10.0 * torch.log10(bilinear_mse)
        hermite_psnr = -10.0 * torch.log10(hermite_mse)
        print(
            "end-to-end raster 4x PSNR: "
            f"bilinear={bilinear_psnr.item():.3f} dB "
            f"hermite={hermite_psnr.item():.3f} dB"
        )
        self.assertTrue(torch.all(radii > 0))
        self.assertEqual(tuple(gradient.shape), (6, self.height, self.width))
        self.assertEqual(tuple(opacity.shape), (1, self.height, self.width))
        self.assertGreater(hermite_psnr.item(), bilinear_psnr.item() + 0.5)

    def test_sr_low_resolution_matches_original_forward(self):
        with torch.inference_mode():
            lowres = self.render_sr()[1]
            original, _, _ = self.rasterizer()(
                self.means,
                torch.zeros_like(self.means),
                self.opacities,
                colors_precomp=self.colors,
                scales=self.scales,
                rotations=self.rotations,
            )
        torch.testing.assert_close(lowres, original, rtol=0.0, atol=0.0)

    def test_empty_scene_preserves_background(self):
        with torch.inference_mode():
            rendered, lowres, radii, depth, gradient, opacity = (
                self.rasterizer().forward_sr(
                    self.means[:0],
                    self.opacities[:0],
                    colors_precomp=self.colors[:0],
                    scales=self.scales[:0],
                    rotations=self.rotations[:0],
                    scale=4,
                )
            )
        expected_lowres = self.background[:, None, None].expand_as(lowres)
        expected_rendered = self.background[:, None, None].expand_as(rendered)
        torch.testing.assert_close(lowres, expected_lowres, rtol=0.0, atol=0.0)
        torch.testing.assert_close(rendered, expected_rendered, rtol=0.0, atol=0.0)
        self.assertEqual(radii.numel(), 0)
        self.assertEqual(torch.count_nonzero(depth).item(), 0)
        self.assertEqual(torch.count_nonzero(gradient).item(), 0)
        self.assertEqual(torch.count_nonzero(opacity).item(), 0)

    def test_end_to_end_gpu_timing(self):
        warmup_iterations = 5
        timed_iterations = 20
        with torch.inference_mode():
            for _ in range(warmup_iterations):
                self.render_sr()
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(timed_iterations):
                self.render_sr()
            end.record()
            torch.cuda.synchronize()
        elapsed_ms = start.elapsed_time(end) / timed_iterations
        print(f"end-to-end raster plus Hermite 4x: {elapsed_ms:.3f} ms/frame")
        self.assertGreater(elapsed_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
