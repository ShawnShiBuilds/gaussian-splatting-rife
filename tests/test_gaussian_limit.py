import unittest

import torch

from scene.gaussian_model import GaussianModel


class GaussianLimitTests(unittest.TestCase):
    def test_mask_is_unchanged_when_within_budget(self):
        mask = torch.tensor([True, False, True])
        scores = torch.tensor([0.1, 0.9, 0.2])

        limited = GaussianModel._limit_densification_mask(mask, scores, 2)

        self.assertTrue(torch.equal(limited, mask))

    def test_mask_keeps_highest_scoring_candidates(self):
        mask = torch.tensor([True, False, True, True])
        scores = torch.tensor([0.1, 100.0, 0.8, 0.4])

        limited = GaussianModel._limit_densification_mask(mask, scores, 2)

        self.assertTrue(torch.equal(limited, torch.tensor([False, False, True, True])))

    def test_zero_budget_selects_no_candidates(self):
        mask = torch.tensor([True, True])
        scores = torch.tensor([0.1, 0.2])

        limited = GaussianModel._limit_densification_mask(mask, scores, 0)

        self.assertFalse(limited.any())


if __name__ == "__main__":
    unittest.main()
