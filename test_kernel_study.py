import csv
import unittest
from itertools import product
from pathlib import Path

import torch
import torch.nn.functional as F

from attention import elu_feature, linear_reference, linear_step
from data import sample
from kernel_study import KERNELS, LENGTHS, SEEDS, relu2_feature, summarize
from model import RecallNet


class KernelTests(unittest.TestCase):
    def test_feature_floor_and_values(self):
        x = torch.tensor([-1000., -1., 0., 0.5, 2.], dtype=torch.float64)
        expected = torch.tensor([0., 0., 0., 0.25, 4.], dtype=x.dtype) + 1e-4
        torch.testing.assert_close(relu2_feature(x), expected)
        for feature in (elu_feature, relu2_feature):
            self.assertTrue(torch.isfinite(feature(x)).all())
            self.assertTrue((feature(x) >= 0).all())

    def test_relu2_reference_gradients_and_streaming(self):
        gen = torch.Generator().manual_seed(7)
        qkv = [torch.randn(2, 3, 11, d, generator=gen, dtype=torch.float64,
                           requires_grad=True) for d in (5, 5, 7)]
        expected = linear_reference(*qkv, feature=relu2_feature)
        actual = KERNELS["relu2"](*qkv)
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
        weights = torch.randn(expected.shape, generator=gen, dtype=expected.dtype)
        g_ref = torch.autograd.grad(expected, qkv, weights)
        g_scan = torch.autograd.grad(actual, qkv, weights)
        torch.testing.assert_close(g_scan, g_ref, atol=1e-9, rtol=1e-9)
        state, outputs = None, []
        for q, k, v in zip(*(x.unbind(2) for x in qkv)):
            y, state = linear_step(q, k, v, state, feature=relu2_feature)
            outputs.append(y)
        torch.testing.assert_close(torch.stack(outputs, 2), expected)

    def test_all_negative_projections(self):
        q = torch.full((1, 2, 6, 4), -10., requires_grad=True)
        k = q.detach().clone().requires_grad_()
        v = torch.ones_like(q, requires_grad=True)
        y = KERNELS["relu2"](q, k, v)
        self.assertTrue(torch.isfinite(y).all())
        for grad in torch.autograd.grad(y.sum(), (q, k, v)):
            self.assertTrue(torch.isfinite(grad).all())

    def test_paired_initialization_and_training_step(self):
        expected = None
        for name, attention in KERNELS.items():
            with self.subTest(method=name):
                torch.manual_seed(42)
                model = RecallNet(attention)
                x, target = sample(4, 8, torch.Generator().manual_seed(42), "cpu")
                pair = (model.state_dict(), x, target)
                if expected is None:
                    expected = pair
                torch.testing.assert_close(pair, expected, atol=0, rtol=0)
                logits = model(x)[:, -8:]
                loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                for p in model.parameters():
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(model.qkv.weight.grad.norm().item(), 0)

    def test_sample_standard_deviation(self):
        rows = [dict(method="elu", test_pairs=8, seed=i, accuracy=x)
                for i, x in enumerate((0.25, 0.5, 0.75))]
        self.assertEqual(summarize(rows), {("elu", 8): (0.5, 0.25)})
        with self.assertRaises(ValueError):
            summarize(rows + rows[:1])

    def test_published_measurements(self):
        path = Path(__file__).parent / "results" / "kernels.csv"
        with path.open(encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        expected = set(product(KERNELS, SEEDS, LENGTHS))
        self.assertEqual(len(rows), len(expected))
        self.assertEqual({(r["method"], int(r["seed"]), int(r["test_pairs"]))
                          for r in rows}, expected)
        for r in rows:
            self.assertEqual((int(r["steps"]), int(r["train_pairs"])), (500, 8))
            hits, total = int(r["correct"]), int(r["queries"])
            self.assertEqual(total, 1024 * int(r["test_pairs"]))
            self.assertTrue(0 <= hits <= total)
            self.assertEqual(float(r["accuracy"]), hits / total)
