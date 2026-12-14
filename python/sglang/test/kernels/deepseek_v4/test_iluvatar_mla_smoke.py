import unittest

import torch

from sglang.srt.utils.common import is_iluvatar


@unittest.skipUnless(is_iluvatar(), "requires an Iluvatar device")
class IluvatarMlaSmokeTest(unittest.TestCase):
    def test_fp8_decode_and_sparse_prefill(self):
        from ixformer.inference.functions import (
            flash_mla_sparse_fwd,
            flash_mla_sparse_with_fp8_kvcache,
        )

        from sglang.kernels.ops.attention.dsv4.norm_rope import (
            fused_k_norm_rope_flashmla,
        )

        device = "cuda"
        page_size = 64
        logical_size = page_size * 584
        padded_size = (logical_size + 575) // 576 * 576
        torch.manual_seed(7)
        key = torch.randn(page_size, 512, device=device, dtype=torch.bfloat16) * 0.01
        cache = torch.zeros(1, padded_size, device=device, dtype=torch.uint8)
        positions = torch.arange(page_size, device=device, dtype=torch.int32)
        locations = torch.arange(page_size, device=device, dtype=torch.int32)
        angles = torch.arange(32, device=device, dtype=torch.float32)
        freqs = torch.complex(
            torch.cos(angles).repeat(page_size, 1),
            torch.sin(angles).repeat(page_size, 1),
        ).contiguous()

        fused_k_norm_rope_flashmla(
            key,
            None,
            1e-6,
            freqs,
            positions,
            locations,
            cache,
            page_size,
        )
        k_cache = cache[:, :logical_size].view(1, page_size, 1, 584)
        query = torch.randn(1, 1, 8, 512, device=device, dtype=torch.bfloat16) * 0.01
        indices = torch.full((1, 1, 64), -1, device=device, dtype=torch.int32)
        indices[0, 0, :32] = torch.arange(32, device=device, dtype=torch.int32)
        lengths = torch.tensor([32], device=device, dtype=torch.int32)
        decode_output = flash_mla_sparse_with_fp8_kvcache(
            q=query,
            k_cache=k_cache.squeeze(2),
            indices=indices,
            topk_length=lengths,
            sm_scale=512**-0.5,
        )
        self.assertTrue(torch.isfinite(decode_output.float()).all())

        kv = torch.randn(32, 1, 512, device=device, dtype=torch.bfloat16)
        prefill_output = flash_mla_sparse_fwd(
            q=query.squeeze(1),
            kv=kv,
            indices=indices,
            sm_scale=512**-0.5,
            d_v=512,
            topk_length=lengths,
        )
        self.assertTrue(torch.isfinite(prefill_output.float()).all())


if __name__ == "__main__":
    unittest.main()
