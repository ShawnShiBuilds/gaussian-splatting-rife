import math
import unittest


def composite_gaussians(x, y, gaussians, background):
    transmittance = 1.0
    dtdx = 0.0
    dtdy = 0.0
    color = [0.0, 0.0, 0.0]
    dcdx = [0.0, 0.0, 0.0]
    dcdy = [0.0, 0.0, 0.0]

    for gaussian in gaussians:
        dx = gaussian["x"] - x
        dy = gaussian["y"] - y
        a, b, c = gaussian["conic"]
        power = -0.5 * (a * dx * dx + c * dy * dy) - b * dx * dy
        alpha_raw = gaussian["opacity"] * math.exp(power)
        alpha = min(0.99, alpha_raw)
        if alpha < 1.0 / 255.0:
            continue
        if transmittance * (1.0 - alpha) < 0.0001:
            break

        dalpha_dx = 0.0 if alpha_raw >= 0.99 else alpha_raw * (a * dx + b * dy)
        dalpha_dy = 0.0 if alpha_raw >= 0.99 else alpha_raw * (b * dx + c * dy)
        dweight_dx = dtdx * alpha + transmittance * dalpha_dx
        dweight_dy = dtdy * alpha + transmittance * dalpha_dy
        for channel in range(3):
            value = gaussian["color"][channel]
            color[channel] += value * transmittance * alpha
            dcdx[channel] += value * dweight_dx
            dcdy[channel] += value * dweight_dy
        dtdx = dtdx * (1.0 - alpha) - transmittance * dalpha_dx
        dtdy = dtdy * (1.0 - alpha) - transmittance * dalpha_dy
        transmittance *= 1.0 - alpha

    for channel in range(3):
        color[channel] += transmittance * background[channel]
        dcdx[channel] += dtdx * background[channel]
        dcdy[channel] += dtdy * background[channel]
    return color, dcdx, dcdy


def limit_tangents(f0, f1, m0, m1):
    delta = f1 - f0
    if abs(delta) < 1.0e-6:
        return 0.0, 0.0
    if m0 * delta <= 0.0:
        m0 = 0.0
    if m1 * delta <= 0.0:
        m1 = 0.0
    scale = min(1.0, 3.0 * abs(delta) / max(abs(m0) + abs(m1), 1.0e-6))
    return m0 * scale, m1 * scale


def hermite(f0, f1, m0, m1, t):
    m0, m1 = limit_tangents(f0, f1, m0, m1)
    t2 = t * t
    t3 = t2 * t
    return (
        (2.0 * t3 - 3.0 * t2 + 1.0) * f0
        + (t3 - 2.0 * t2 + t) * m0
        + (-2.0 * t3 + 3.0 * t2) * f1
        + (t3 - t2) * m1
    )


def sample_grid(function, derivative_x, derivative_y, width, height):
    values = [[function(x, y) for x in range(width)] for y in range(height)]
    dx = [[derivative_x(x, y) for x in range(width)] for y in range(height)]
    dy = [[derivative_y(x, y) for x in range(width)] for y in range(height)]
    return values, dx, dy


def mixed_derivative(dx, dy, x, y):
    width = len(dx[0])
    height = len(dx)
    if y == 0:
        dfx_dy = dx[y + 1][x] - dx[y][x]
    elif y == height - 1:
        dfx_dy = dx[y][x] - dx[y - 1][x]
    else:
        dfx_dy = 0.5 * (dx[y + 1][x] - dx[y - 1][x])
    if x == 0:
        dfy_dx = dy[y][x + 1] - dy[y][x]
    elif x == width - 1:
        dfy_dx = dy[y][x] - dy[y][x - 1]
    else:
        dfy_dx = 0.5 * (dy[y][x + 1] - dy[y][x - 1])
    return 0.5 * (dfx_dy + dfy_dx)


def reconstruct(values, dx, dy, x, y, use_hermite):
    width = len(values[0])
    height = len(values)
    x = min(max(x, 0.0), width - 1.0)
    y = min(max(y, 0.0), height - 1.0)
    x0 = int(math.floor(x))
    y0 = int(math.floor(y))
    x1 = min(x0 + 1, width - 1)
    y1 = min(y0 + 1, height - 1)
    u = x - x0
    v = y - y0
    f00, f10 = values[y0][x0], values[y0][x1]
    f01, f11 = values[y1][x0], values[y1][x1]
    if not use_hermite or x0 == x1 or y0 == y1:
        return (1.0 - v) * ((1.0 - u) * f00 + u * f10) + v * (
            (1.0 - u) * f01 + u * f11
        )

    row0 = hermite(f00, f10, dx[y0][x0], dx[y0][x1], u)
    row1 = hermite(f01, f11, dx[y1][x0], dx[y1][x1], u)
    row_dy0 = hermite(
        dy[y0][x0],
        dy[y0][x1],
        mixed_derivative(dx, dy, x0, y0),
        mixed_derivative(dx, dy, x1, y0),
        u,
    )
    row_dy1 = hermite(
        dy[y1][x0],
        dy[y1][x1],
        mixed_derivative(dx, dy, x0, y1),
        mixed_derivative(dx, dy, x1, y1),
        u,
    )
    result = hermite(row0, row1, row_dy0, row_dy1, v)
    return min(max(result, min(f00, f10, f01, f11) - 1.0 / 1024.0),
               max(f00, f10, f01, f11) + 1.0 / 1024.0)


def psnr(mse):
    return float("inf") if mse == 0.0 else -10.0 * math.log10(mse)


class RasterGradientTests(unittest.TestCase):
    def test_analytic_gradient_matches_finite_difference(self):
        gaussians = [
            {"x": 3.2, "y": 2.7, "conic": (0.31, 0.04, 0.22), "opacity": 0.72,
             "color": (0.9, 0.2, 0.1)},
            {"x": 4.1, "y": 3.5, "conic": (0.18, -0.03, 0.27), "opacity": 0.55,
             "color": (0.1, 0.8, 0.4)},
            {"x": 2.4, "y": 4.0, "conic": (0.25, 0.02, 0.19), "opacity": 0.43,
             "color": (0.2, 0.3, 0.95)},
        ]
        background = (0.13, 0.21, 0.34)
        x, y = 3.45, 3.15
        epsilon = 1.0e-4
        _, analytic_dx, analytic_dy = composite_gaussians(x, y, gaussians, background)
        plus_x = composite_gaussians(x + epsilon, y, gaussians, background)[0]
        minus_x = composite_gaussians(x - epsilon, y, gaussians, background)[0]
        plus_y = composite_gaussians(x, y + epsilon, gaussians, background)[0]
        minus_y = composite_gaussians(x, y - epsilon, gaussians, background)[0]
        for channel in range(3):
            numeric_dx = (plus_x[channel] - minus_x[channel]) / (2.0 * epsilon)
            numeric_dy = (plus_y[channel] - minus_y[channel]) / (2.0 * epsilon)
            self.assertAlmostEqual(analytic_dx[channel], numeric_dx, places=7)
            self.assertAlmostEqual(analytic_dy[channel], numeric_dy, places=7)


class HermiteReconstructionTests(unittest.TestCase):
    @staticmethod
    def function(x, y):
        return 0.5 + 0.18 * math.sin(0.31 * x) + 0.14 * math.cos(0.27 * y) + 0.08 * math.sin(0.13 * x + 0.19 * y)

    @staticmethod
    def derivative_x(x, y):
        return 0.18 * 0.31 * math.cos(0.31 * x) + 0.08 * 0.13 * math.cos(0.13 * x + 0.19 * y)

    @staticmethod
    def derivative_y(x, y):
        return -0.14 * 0.27 * math.sin(0.27 * y) + 0.08 * 0.19 * math.cos(0.13 * x + 0.19 * y)

    def test_constant_and_linear_reconstruction(self):
        for function, dx_value, dy_value in (
            (lambda x, y: 0.37, 0.0, 0.0),
            (lambda x, y: 0.1 + 0.02 * x + 0.03 * y, 0.02, 0.03),
        ):
            values, dx, dy = sample_grid(
                function, lambda x, y: dx_value, lambda x, y: dy_value, 12, 10
            )
            for yi in range(2, 8):
                for xi in range(2, 10):
                    x = xi + 0.375
                    y = yi + 0.625
                    self.assertAlmostEqual(reconstruct(values, dx, dy, x, y, True), function(x, y), places=12)

    def test_hermite_improves_smooth_signal_psnr(self):
        width, height, scale = 32, 24, 4
        values, dx, dy = sample_grid(
            self.function, self.derivative_x, self.derivative_y, width, height
        )
        bilinear_error = 0.0
        hermite_error = 0.0
        count = 0
        for yh in range(scale, height * scale - scale):
            for xh in range(scale, width * scale - scale):
                x = (xh + 0.5) / scale - 0.5
                y = (yh + 0.5) / scale - 0.5
                expected = self.function(x, y)
                bilinear_error += (reconstruct(values, dx, dy, x, y, False) - expected) ** 2
                hermite_error += (reconstruct(values, dx, dy, x, y, True) - expected) ** 2
                count += 1
        bilinear_psnr = psnr(bilinear_error / count)
        hermite_psnr = psnr(hermite_error / count)
        print(f"smooth 4x PSNR: bilinear={bilinear_psnr:.3f} dB hermite={hermite_psnr:.3f} dB")
        self.assertGreater(hermite_psnr, bilinear_psnr + 8.0)

    def test_hermite_improves_synthetic_gaussian_scene(self):
        width, height, scale = 24, 18, 4
        gaussians = [
            {"x": 7.3, "y": 6.4, "conic": (0.055, 0.008, 0.041), "opacity": 0.72,
             "color": (0.88, 0.22, 0.12)},
            {"x": 14.7, "y": 8.8, "conic": (0.037, -0.006, 0.052), "opacity": 0.63,
             "color": (0.12, 0.78, 0.35)},
            {"x": 11.1, "y": 12.5, "conic": (0.048, 0.004, 0.035), "opacity": 0.58,
             "color": (0.20, 0.31, 0.91)},
        ]
        background = (0.07, 0.10, 0.16)
        values = [[] for _ in range(3)]
        dx = [[] for _ in range(3)]
        dy = [[] for _ in range(3)]
        for y in range(height):
            rows = [[] for _ in range(3)]
            rows_dx = [[] for _ in range(3)]
            rows_dy = [[] for _ in range(3)]
            for x in range(width):
                color, gradient_x, gradient_y = composite_gaussians(x, y, gaussians, background)
                for channel in range(3):
                    rows[channel].append(color[channel])
                    rows_dx[channel].append(gradient_x[channel])
                    rows_dy[channel].append(gradient_y[channel])
            for channel in range(3):
                values[channel].append(rows[channel])
                dx[channel].append(rows_dx[channel])
                dy[channel].append(rows_dy[channel])

        bilinear_error = 0.0
        hermite_error = 0.0
        count = 0
        for yh in range(scale, height * scale - scale):
            for xh in range(scale, width * scale - scale):
                x = (xh + 0.5) / scale - 0.5
                y = (yh + 0.5) / scale - 0.5
                expected = composite_gaussians(x, y, gaussians, background)[0]
                for channel in range(3):
                    bilinear = reconstruct(values[channel], dx[channel], dy[channel], x, y, False)
                    gradient_aware = reconstruct(values[channel], dx[channel], dy[channel], x, y, True)
                    bilinear_error += (bilinear - expected[channel]) ** 2
                    hermite_error += (gradient_aware - expected[channel]) ** 2
                    count += 1

        bilinear_psnr = psnr(bilinear_error / count)
        hermite_psnr = psnr(hermite_error / count)
        print(f"synthetic 3DGS 4x PSNR: bilinear={bilinear_psnr:.3f} dB hermite={hermite_psnr:.3f} dB")
        self.assertGreater(hermite_psnr, bilinear_psnr + 4.0)


if __name__ == "__main__":
    unittest.main()
