import unittest

import torch

from attention import linear_reference, linear_step, softmax_attention
from bench_decode import cache_bytes, linear_prefix, softmax_step


class DecodeTests(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(17)
        self.q, self.k, self.v = [
            torch.randn(2, 3, 9, d, dtype=torch.double, generator=gen)
            for d in (5, 5, 7)
        ]

    def test_softmax_matches_full_last_position(self):
        q, k, v = self.q, self.k, self.v
        keys, values = torch.empty_like(k), torch.empty_like(v)
        for t in range(q.size(2)):
            active = (keys[:, :, :t+1], values[:, :, :t+1])
            y, cache = softmax_step(q[:, :, t], k[:, :, t], v[:, :, t], active)
            full = softmax_attention(q[:, :, :t+1], k[:, :, :t+1], v[:, :, :t+1])
            torch.testing.assert_close(y, full[:, :, -1])
            self.assertIs(cache[0], active[0])
            self.assertIs(cache[1], active[1])
        torch.testing.assert_close((keys, values), (k, v))

    def test_single_query_sees_all_history_and_itself(self):
        # Equal logits must average all three values, including the new value.
        q = torch.zeros(1, 1, 1)
        keys = torch.zeros(1, 1, 3, 1)
        values = torch.tensor([1., 3., 0.]).view_as(keys)
        y, _ = softmax_step(q, q, torch.full_like(q, 8.), (keys, values))
        torch.testing.assert_close(y, torch.full_like(q, 4.))

    def test_linear_matches_full_last_position(self):
        q, k, v = self.q, self.k, self.v
        for t in (0, 1, 8):
            state = linear_prefix(k[:, :, :t], v[:, :, :t])
            y, updated = linear_step(q[:, :, t], k[:, :, t], v[:, :, t], state)
            full = linear_reference(q[:, :, :t+1], k[:, :, :t+1], v[:, :, :t+1])
            torch.testing.assert_close(y, full[:, :, -1])
            torch.testing.assert_close(updated, linear_prefix(k[:, :, :t+1], v[:, :, :t+1]))

    def test_cache_bytes_count_actual_tensors(self):
        self.assertEqual(cache_bytes((self.k, self.v)), 2 * 3 * 9 * (5 + 7) * 8)
        self.assertEqual(cache_bytes(linear_prefix(self.k, self.v)), 2 * 3 * (5 * 7 + 5) * 8)
        for length in (16, 64):
            kv = tuple(torch.ones(1, 4, length + 1, 32, dtype=torch.float32) for _ in range(2))
            prefix = tuple(t[:, :, :-1] for t in kv)
            state = linear_prefix(*prefix)
            self.assertEqual(cache_bytes(prefix), length * 1024)
            self.assertEqual(cache_bytes(kv), (length + 1) * 1024)
            self.assertEqual(cache_bytes(state), 16896)


if __name__ == "__main__":
    unittest.main()
