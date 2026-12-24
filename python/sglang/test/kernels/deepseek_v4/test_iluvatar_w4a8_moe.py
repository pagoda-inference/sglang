import unittest
from types import SimpleNamespace

import torch
from torch.nn import Parameter

from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    IluvatarCompressedTensorsW4A8Int8DynamicMoE,
)
from sglang.srt.utils.common import is_iluvatar


@unittest.skipUnless(is_iluvatar(), "requires an Iluvatar device")
class IluvatarW4A8MoESmokeTest(unittest.TestCase):
    def _make_layer(self):
        layer = torch.nn.Module()
        layer.w13_weight = Parameter(
            torch.randint(-127, 128, (8, 512, 256), device="cuda", dtype=torch.int8),
            requires_grad=False,
        )
        layer.w2_weight = Parameter(
            torch.randint(-127, 128, (8, 512, 128), device="cuda", dtype=torch.int8),
            requires_grad=False,
        )
        layer.w13_weight_scale = Parameter(
            torch.rand(8, 512, device="cuda", dtype=torch.float32) + 0.5,
            requires_grad=False,
        )
        layer.w2_weight_scale = Parameter(
            torch.rand(8, 512, device="cuda", dtype=torch.float32) + 0.5,
            requires_grad=False,
        )
        return layer

    def test_topk6_dynamic_int8_moe(self):
        torch.manual_seed(7)
        layer = self._make_layer()
        scheme = IluvatarCompressedTensorsW4A8Int8DynamicMoE()
        scheme.create_moe_runner(layer, SimpleNamespace())

        hidden_states = torch.randn(4, 512, device="cuda", dtype=torch.bfloat16)
        topk_ids = torch.randint(
            0, 8, (4, 6), device="cuda", dtype=torch.int32
        )
        topk_weights = torch.rand(4, 6, device="cuda", dtype=torch.float32)
        dispatch_output = StandardDispatchOutput(
            hidden_states=hidden_states,
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(topk_weights, topk_ids, None),
        )

        output = scheme.apply_weights(layer, dispatch_output).hidden_states

        self.assertEqual(tuple(output.shape), (4, 512))
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(output.float()).all())

    def test_topk6_nn_device_counts_moe(self):
        torch.manual_seed(7)
        layer = self._make_layer()
        layer.w2_weight = Parameter(
            torch.randint(-127, 128, (8, 256, 256), device="cuda", dtype=torch.int8),
            requires_grad=False,
        )
        layer.w2_weight_scale = Parameter(
            torch.rand(8, 512, device="cuda", dtype=torch.float32) + 0.5,
            requires_grad=False,
        )
        layer.iluvatar_w4a8_format = "NN"
        scheme = IluvatarCompressedTensorsW4A8Int8DynamicMoE()
        scheme.create_moe_runner(layer, SimpleNamespace())

        hidden_states = torch.randn(4, 512, device="cuda", dtype=torch.bfloat16)
        topk_ids = torch.randint(
            0, 8, (4, 6), device="cuda", dtype=torch.int32
        )
        topk_weights = torch.rand(4, 6, device="cuda", dtype=torch.float32)
        dispatch_output = StandardDispatchOutput(
            hidden_states=hidden_states,
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(topk_weights, topk_ids, None),
        )

        output = scheme.apply_weights(layer, dispatch_output).hidden_states

        self.assertEqual(tuple(output.shape), (4, 512))
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(output.float()).all())

    def test_topk6_empty_local_expert_batch(self):
        torch.manual_seed(7)
        layer = self._make_layer()
        scheme = IluvatarCompressedTensorsW4A8Int8DynamicMoE()
        scheme.create_moe_runner(layer, SimpleNamespace())

        hidden_states = torch.randn(4, 512, device="cuda", dtype=torch.bfloat16)
        topk_ids = torch.full((4, 6), -1, device="cuda", dtype=torch.int32)
        topk_weights = torch.rand(4, 6, device="cuda", dtype=torch.float32)
        dispatch_output = StandardDispatchOutput(
            hidden_states=hidden_states,
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(topk_weights, topk_ids, None),
        )

        output = scheme.apply_weights(layer, dispatch_output).hidden_states

        self.assertEqual(tuple(output.shape), (4, 512))
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertEqual(output.abs().max().item(), 0.0)

    def test_topk6_mixed_invalid_slots(self):
        torch.manual_seed(11)
        layer = self._make_layer()
        scheme = IluvatarCompressedTensorsW4A8Int8DynamicMoE()
        scheme.create_moe_runner(layer, SimpleNamespace())

        hidden_states = torch.randn(4, 512, device="cuda", dtype=torch.bfloat16)
        topk_ids = torch.tensor(
            [
                [0, 1, -1, -1, -1, -1],
                [2, 3, -1, -1, -1, -1],
                [4, 5, -1, -1, -1, -1],
                [-1, -1, -1, -1, -1, -1],
            ],
            device="cuda",
            dtype=torch.int32,
        )
        topk_weights = torch.rand(4, 6, device="cuda", dtype=torch.float32)
        topk_weights[topk_ids < 0] = float("nan")
        dispatch_output = StandardDispatchOutput(
            hidden_states=hidden_states,
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(topk_weights, topk_ids, None),
        )

        output = scheme.apply_weights(layer, dispatch_output).hidden_states

        self.assertEqual(tuple(output.shape), (4, 512))
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(output.float()).all())
        self.assertEqual(output[3].abs().max().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
