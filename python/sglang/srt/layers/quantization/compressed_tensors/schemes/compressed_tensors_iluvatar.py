from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional

import torch
import torch.nn.functional as F
from torch.nn import Parameter

from sglang.srt.layers.parameter import ChannelQuantScaleParameter, ModelWeightParameter
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsLinearScheme,
    CompressedTensorsMoEScheme,
)
from sglang.srt.utils import set_weight_attrs

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )

__all__ = [
    "IluvatarCompressedTensorsW8A8Int8",
    "IluvatarCompressedTensorsW8A16BMM",
    "IluvatarCompressedTensorsW4A8Int8DynamicMoE",
]

class IluvatarCompressedTensorsW8A8Int8(CompressedTensorsLinearScheme):
    def create_weights(
        self,
        layer: torch.nn.Module,
        output_partition_sizes: list[int],
        input_size_per_partition: int,
        params_dtype: torch.dtype,
        weight_loader: Callable,
        **kwargs,
    ) -> None:
        output_size_per_partition = sum(output_partition_sizes)
        layer.logical_widths = output_partition_sizes

        weight = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition,
                dtype=torch.int8,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        weight_scale = ChannelQuantScaleParameter(
            data=torch.empty((output_size_per_partition, 1), dtype=torch.float32),
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_scale", weight_scale)
        layer.input_scale = None
        layer.input_zero_point = None

    @classmethod
    def get_min_capability(cls) -> int:
        return 70

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = layer.weight.data
        padded_k = (weight.shape[-1] + 63) // 64 * 64
        if padded_k != weight.shape[-1]:
            weight = F.pad(weight, (0, padded_k - weight.shape[-1]))
        layer.weight = Parameter(weight.contiguous(), requires_grad=False)
        layer.weight_scale = Parameter(
            layer.weight_scale.data.reshape(-1).contiguous(),
            requires_grad=False,
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor],
    ) -> torch.Tensor:
        from ixformer.inference.functions.w8a8 import scaled_int8_quant, w8a8

        input_shape = x.shape
        x_2d = x.reshape(-1, input_shape[-1])
        x_q, x_scale = scaled_int8_quant(x_2d)
        padded_k = layer.weight.shape[-1]
        if x_q.shape[-1] > padded_k:
            raise ValueError(
                "Iluvatar W8A8 activation width exceeds padded weight width: "
                f"{x_q.shape[-1]} > {padded_k}"
            )
        if x_q.shape[-1] < padded_k:
            x_q = F.pad(x_q, (0, padded_k - x_q.shape[-1]))
        output = w8a8(
            x_q,
            layer.weight,
            x_scale,
            layer.weight_scale,
            bias=bias,
            format="TN",
            out_dtype=x.dtype,
        )
        return output.reshape(*input_shape[:-1], output.shape[-1])


class IluvatarCompressedTensorsW8A16BMM(CompressedTensorsLinearScheme):
    def __init__(self, gemm_format: Optional[str] = None) -> None:
        self.gemm_format = gemm_format

    def create_weights(
        self,
        layer: torch.nn.Module,
        output_partition_sizes: list[int],
        input_size_per_partition: int,
        params_dtype: torch.dtype,
        weight_loader: Callable,
        **kwargs,
    ) -> None:
        output_size_per_partition = sum(output_partition_sizes)
        layer.logical_widths = output_partition_sizes

        weight = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition,
                dtype=torch.int8,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        weight_scale = ChannelQuantScaleParameter(
            data=torch.empty((output_size_per_partition, 1), dtype=torch.float32),
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_scale", weight_scale)

    @classmethod
    def get_min_capability(cls) -> int:
        return 70

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        bmm_geom = getattr(layer, "bmm_geom", None)
        if bmm_geom is not None:
            layer.weight = Parameter(layer.weight.data.contiguous(), requires_grad=False)
            layer.weight_scale = Parameter(
                layer.weight_scale.data.contiguous(), requires_grad=False
            )
            layer.use_iluvatar_w8a16_2d = True
            return

        layer.weight = Parameter(layer.weight.data.contiguous(), requires_grad=False)
        layer.weight_scale = Parameter(
            layer.weight_scale.data.contiguous(), requires_grad=False
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if hasattr(layer, "W_repacked"):
            raise NotImplementedError(
                "Iluvatar wo_a W8A16 BMM is applied by DeepseekV4 attention"
            )

        from ixformer.inference.functions.ops.gemm.int8.w8a16 import w8a16

        weight_scale = layer.weight_scale.to(dtype=x.dtype).reshape(1, -1)
        return w8a16(
            x,
            layer.weight,
            weight_scale,
            group_size=-1,
            format="TN",
            bias=bias,
        )


class IluvatarCompressedTensorsW4A8Int8DynamicMoE(CompressedTensorsMoEScheme):
    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

        if hidden_size < 256 or hidden_size % 128 != 0:
            raise ValueError(
                "Iluvatar W4A8 MoE requires hidden_size >= 256 and divisible by 128; "
                f"got {hidden_size}"
            )
        if (
            intermediate_size_per_partition < 256
            or intermediate_size_per_partition % 128 != 0
        ):
            raise ValueError(
                "Iluvatar W4A8 MoE requires each rank's intermediate size >= 256 "
                f"and divisible by 128; got {intermediate_size_per_partition}. "
                "Use expert parallelism instead of MoE tensor parallelism."
            )

        w13_output_size = 2 * intermediate_size_per_partition
        w2_output_size = hidden_size
        extra_weight_attrs["quant_method"] = FusedMoeWeightScaleSupported.CHANNEL.value

        w13_weight = Parameter(
            torch.empty(
                num_experts,
                w13_output_size,
                hidden_size // 2,
                dtype=torch.int8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w2_weight = Parameter(
            torch.empty(
                num_experts,
                w2_output_size,
                intermediate_size_per_partition // 2,
                dtype=torch.int8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        w13_weight_scale = Parameter(
            torch.empty(num_experts, 1, w13_output_size, dtype=torch.float32),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)
        set_weight_attrs(w13_weight_scale, extra_weight_attrs)
        w13_weight_scale.is_transposed = True

        w2_weight_scale = Parameter(
            torch.empty(num_experts, 1, w2_output_size, dtype=torch.float32),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_scale", w2_weight_scale)
        set_weight_attrs(w2_weight_scale, extra_weight_attrs)
        w2_weight_scale.is_transposed = True

    @classmethod
    def get_min_capability(cls) -> int:
        return 70

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.w13_weight = Parameter(
            layer.w13_weight.data.contiguous(), requires_grad=False
        )
        layer.w2_weight = Parameter(
            layer.w2_weight.data.contiguous(), requires_grad=False
        )
        layer.w13_weight_scale = Parameter(
            layer.w13_weight_scale.data.reshape(
                layer.w13_weight.shape[0], layer.w13_weight.shape[1]
            ).contiguous(),
            requires_grad=False,
        )
        layer.w2_weight_scale = Parameter(
            layer.w2_weight_scale.data.reshape(
                layer.w2_weight.shape[0], layer.w2_weight.shape[1]
            ).contiguous(),
            requires_grad=False,
        )

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ) -> None:
        self.moe_runner_config = moe_runner_config
        moe_runner_config.layer = layer
        moe_runner_config.runner_backend = None

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from ixformer.inference.functions.ops.moe.moe import (
            activation_dynamic_scaled_int8,
            moe_compute_token_index,
            moe_expand_input_dynamic_scaled_int8,
            moe_output_reduce_sum,
            moe_w4a8_group_gemm,
        )
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        original_dtype = dispatch_output.hidden_states.dtype
        hidden_states = dispatch_output.hidden_states
        if hidden_states.dtype != torch.bfloat16:
            hidden_states = hidden_states.to(dtype=torch.bfloat16)

        topk_ids = dispatch_output.topk_output.topk_ids
        if topk_ids.dtype != torch.int32:
            topk_ids = topk_ids.to(dtype=torch.int32)
        topk_weights = dispatch_output.topk_output.topk_weights
        if topk_weights.dtype not in (torch.bfloat16, torch.float32):
            topk_weights = topk_weights.to(dtype=torch.float32)

        num_experts = layer.w13_weight.shape[0]
        topk = topk_ids.shape[-1]
        valid_slots = (topk_ids >= 0) & (topk_ids < num_experts)
        safe_topk_ids = torch.where(
            valid_slots, topk_ids, torch.zeros_like(topk_ids)
        )
        safe_topk_weights = torch.where(
            valid_slots, topk_weights, torch.zeros_like(topk_weights)
        )
        src_to_dst, dst_to_src, expert_sizes_gpu, _ = moe_compute_token_index(
            safe_topk_ids,
            num_experts,
        )
        expert_sizes_cpu = expert_sizes_gpu.cpu()
        expanded_rows = int(expert_sizes_cpu.sum().item())
        if expanded_rows == 0:
            return StandardCombineInput(
                dispatch_output.hidden_states.new_zeros(
                    dispatch_output.hidden_states.shape
                )
            )

        if layer.w13_weight_scale.shape != layer.w13_weight.shape[:2]:
            raise ValueError(
                "Iluvatar W4A8 w13 scale shape "
                f"{tuple(layer.w13_weight_scale.shape)} does not match kernel layout"
            )
        if layer.w2_weight_scale.shape != layer.w2_weight.shape[:2]:
            raise ValueError(
                "Iluvatar W4A8 w2 scale shape "
                f"{tuple(layer.w2_weight_scale.shape)} does not match kernel layout"
            )
        if layer.w13_weight.shape[-1] * 2 != hidden_states.shape[-1]:
            raise ValueError(
                "Iluvatar W4A8 w13 K dimension does not match hidden_states"
            )
        expanded_hidden, input_scales = moe_expand_input_dynamic_scaled_int8(
            hidden_states,
            dst_to_src,
            expanded_rows,
            topk,
        )
        intermediate = moe_w4a8_group_gemm(
            expanded_hidden,
            layer.w13_weight,
            input_scales,
            layer.w13_weight_scale,
            torch.bfloat16,
            expert_sizes_cpu,
            format="TN",
            version=2,
            group_size=-1,
        )
        intermediate_q, intermediate_scales = activation_dynamic_scaled_int8(
            intermediate,
            act_type="swiglu",
            limit=getattr(self.moe_runner_config, "swiglu_limit", None),
        )
        if layer.w2_weight.shape[-1] * 2 != intermediate_q.shape[-1]:
            raise ValueError(
                "Iluvatar W4A8 w2 K dimension does not match intermediate states"
            )
        expert_output = moe_w4a8_group_gemm(
            intermediate_q,
            layer.w2_weight,
            intermediate_scales,
            layer.w2_weight_scale,
            torch.bfloat16,
            expert_sizes_cpu,
            format="TN",
            version=2,
            group_size=-1,
        )

        token_rows = expert_output[src_to_dst.clamp(min=0)]
        token_rows = token_rows.masked_fill(
            (~valid_slots).reshape(-1, 1), 0.0
        )
        token_rows = token_rows.reshape(hidden_states.shape[0], topk, -1)
        output = moe_output_reduce_sum(
            token_rows,
            safe_topk_weights.to(dtype=torch.float32),
        )
        return StandardCombineInput(output.to(dtype=original_dtype))
