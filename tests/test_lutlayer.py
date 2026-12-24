import unittest

import torch

from llnn.lutlayer import LUTLayer


class TestConnectivity(unittest.TestCase):
    def test_restore_wiring(self):
        layer = LUTLayer(8, n_luts=16).eval()
        restored = LUTLayer(8, n_luts=16).eval()
        restored.indices.copy_((layer.indices + 1) % 8)
        restored.load_state_dict(layer.state_dict())
        self.assertTrue(torch.equal(layer.indices, restored.indices))
        x = torch.eye(8)
        self.assertTrue(torch.equal(layer(x), restored(x)))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_move_wiring(self):
        layer = LUTLayer(8, n_luts=16).cuda()
        self.assertEqual(layer.indices.device, layer.w.device)
        self.assertEqual(layer.cpu().indices.device.type, 'cpu')
