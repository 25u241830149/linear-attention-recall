import unittest

import torch

from attention import linear_reference, linear_scan, linear_step, softmax_attention
from data import KEYS, VALUES, sample
from model import RecallNet


class BaselineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.qkv = [torch.randn(2, 3, 13, d, dtype=torch.double, requires_grad=True)
                    for d in (5, 5, 7)]

    def test_parallel_and_recurrent_match_reference(self):
        q, k, v = self.qkv
        expected = linear_reference(q, k, v)
        torch.testing.assert_close(linear_scan(q, k, v), expected)
        state, ys = None, []
        for i in range(q.size(2)):
            y, state = linear_step(q[:, :, i], k[:, :, i], v[:, :, i], state)
            self.assertEqual(state[0].shape, (2, 3, 5, 7))
            self.assertEqual(state[1].shape, (2, 3, 5))
            ys.append(y)
        torch.testing.assert_close(torch.stack(ys, 2), expected)

    def test_input_gradients(self):
        ref = linear_reference(*self.qkv)
        weight = torch.randn_like(ref)
        expected = torch.autograd.grad(ref, self.qkv, weight)
        actual = torch.autograd.grad(linear_scan(*self.qkv), self.qkv, weight)
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)

    def test_zero_denominator(self):
        q, k, v = self.qkv
        result = linear_scan(q, k * 0 - 1000, v)
        torch.testing.assert_close(result, torch.zeros_like(result))

    def test_labels_and_repeatability(self):
        for n in (1, 8, KEYS):
            x, y = sample(4, n, torch.Generator().manual_seed(2), "cpu")
            self.assertEqual(tuple(x.shape), (4, 3*n))
            self.assertEqual(tuple(y.shape), (4, n))
            self.assertTrue(((y >= 0) & (y < VALUES)).all())
            torch.testing.assert_close((x, y), sample(4, n, torch.Generator().manual_seed(2), "cpu"))
            for seq, answer in zip(x.tolist(), y.tolist()):
                kv = dict(zip(seq[:2*n:2], seq[1:2*n:2]))
                self.assertEqual(len(kv), n)
                self.assertEqual(set(kv), set(seq[-n:]))
                self.assertEqual([kv[q] - KEYS for q in seq[-n:]], answer)
        for n in (0, KEYS + 1):
            with self.assertRaises(ValueError):
                sample(1, n, torch.Generator(), "cpu")

    def test_no_future_leakage(self):
        x, _ = sample(4, 8, torch.Generator(), "cpu")
        for fn in (softmax_attention, linear_scan):
            model = RecallNet(fn, width=32).eval()
            full = model(x)
            for t in (1, 3, 16, 21):
                torch.testing.assert_close(model(x[:, :t]), full[:, :t], atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
