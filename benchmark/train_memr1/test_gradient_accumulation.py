#!/usr/bin/env python3

import unittest

import torch

from gradient_accumulation import (
    partial_window_rescale_factor,
    rescale_partial_window_gradients,
)


class GradientAccumulationTest(unittest.TestCase):
    def test_full_window_is_strict_noop(self) -> None:
        parameter = torch.nn.Parameter(torch.tensor([3.0]))
        parameter.grad = torch.tensor([2.0])
        factor, scaled = rescale_partial_window_gradients([parameter], 8, 8)
        self.assertEqual(factor, 1.0)
        self.assertEqual(scaled, 0)
        self.assertEqual(parameter.grad.item(), 2.0)

    def test_partial_five_of_eight_recovers_mean_scale(self) -> None:
        parameter = torch.nn.Parameter(torch.tensor([3.0]))
        # Five unit episode gradients, each divided by configured accum=8.
        parameter.grad = torch.tensor([5.0 / 8.0])
        factor, scaled = rescale_partial_window_gradients([parameter], 8, 5)
        self.assertEqual(factor, 1.6)
        self.assertEqual(scaled, 1)
        self.assertAlmostEqual(parameter.grad.item(), 1.0, places=6)

    def test_missing_gradients_are_ignored(self) -> None:
        with_grad = torch.nn.Parameter(torch.tensor([1.0]))
        without_grad = torch.nn.Parameter(torch.tensor([1.0]))
        with_grad.grad = torch.tensor([0.25])
        factor, scaled = rescale_partial_window_gradients(
            [with_grad, without_grad], 4, 1
        )
        self.assertEqual(factor, 4.0)
        self.assertEqual(scaled, 1)
        self.assertEqual(with_grad.grad.item(), 1.0)
        self.assertIsNone(without_grad.grad)

    def test_rejects_invalid_window_sizes(self) -> None:
        for configured, observed in [(0, 1), (8, 0), (8, 9)]:
            with self.subTest(configured=configured, observed=observed):
                with self.assertRaises(ValueError):
                    partial_window_rescale_factor(configured, observed)


if __name__ == "__main__":
    unittest.main()
