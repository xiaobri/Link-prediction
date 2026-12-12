import unittest

import torch

from round8.diagnose import FrozenKernel


class FrozenKernelTests(unittest.TestCase):
    def test_fixed_mixture_keeps_the_trained_scorer_and_source_features(self) -> None:
        torch.manual_seed(36)
        net = FrozenKernel().eval()
        contexts = torch.randn(33, 16)
        mean_kernel = net.kernels(contexts).mean(0)
        before = {name: p.detach().clone() for name, p in net.named_parameters()}
        net.freeze(contexts)
        with self.assertRaises(RuntimeError):
            net.freeze(contexts)
        for name, p in net.named_parameters():
            torch.testing.assert_close(p, before[name])
        x = torch.randn(3, 2, 128)
        x[:, :, 112:] = contexts[:3, None, :]
        torch.testing.assert_close(net.kernels(x[:, 0, 112:]), mean_kernel.expand(3, -1, -1, -1))
        expected = x.clone()
        for lo, hi, weights in [(64, 96, mean_kernel[0]), (96, 112, mean_kernel[1])]:
            expected[:, :, lo:hi] = (x[:, :, lo:hi].reshape(-1, 8) @ weights).reshape(3, 2, hi-lo)
        torch.testing.assert_close(net(x), net.scorer(expected).squeeze(-1))


if __name__ == "__main__":
    unittest.main()
