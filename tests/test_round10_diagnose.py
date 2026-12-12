import unittest

import torch

from round10.diagnose import compare
from round10.model import EvidenceRanker


class PriorityDiagnosticTests(unittest.TestCase):
    def test_disable_priorities_matches_fixed_model_with_same_parameters(self) -> None:
        torch.manual_seed(81)
        x = torch.randn(5, 6, 128)
        x[:, :, 112:] = x[:, :1, 112:].clone()
        paths = torch.randint(1, 255, (5, 6, 8, 16), dtype=torch.uint8)
        paths[..., 0] = 255
        paths[0] = 0
        paths[1, :, 1:] = 0
        net = EvidenceRanker("rerank").eval()
        control = EvidenceRanker("fixed").eval()
        control.load_state_dict(net.state_dict())
        a, b, top = compare(net, x, paths)
        torch.testing.assert_close(a, net(x, paths))
        torch.testing.assert_close(b, control(x, paths))
        torch.testing.assert_close(a[:2], b[:2], rtol=0, atol=0)
        self.assertEqual(top[:2].count_nonzero(), 0)
        self.assertTrue((a[2:] != b[2:]).any())
