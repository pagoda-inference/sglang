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


def _repack_tn_to_nn_int4(weight: torch.Tensor) -> torch.Tensor:
    experts, output_channels, packed_input_channels = weight.shape
    input_channels = packed_input_channels * 2
    packed_chunks = weight.view(
        experts, output_channels, input_channels // 32, 16
    )
    low = packed_chunks & 0x07
    low_sign = (packed_chunks >> 3) & 1
    low = (low - low_sign * 8).clamp(-8, 7)
    high = (packed_chunks >> 4) & 0x07
    high_sign = (packed_chunks >> 7) & 1
    high = (high - high_sign * 8).clamp(-8, 7)
    logical = torch.cat((low, high), dim=-1)
    logical = logical.view(experts, output_channels, input_channels)
    logical = logical.transpose(1, 2).contiguous()

    output_channels = logical.shape[-1]
    logical = logical.view(
        experts,
        input_channels // 32,
        2,
        16,
        output_channels // 32,
        2,
        16,
    )
    logical = logical.permute(0, 1, 5, 3, 4, 2, 6).contiguous()
    logical = logical.view(experts, input_channels, output_channels)
    logical_chunks = logical.view(
        experts, input_channels, output_channels // 32, 2, 16
    )
    low_quant = logical_chunks[..., 0, :]
    high_quant = logical_chunks[..., 1, :]
    low_packed = ((low_quant < 0).to(torch.int8) * 8) + (low_quant & 0x07)
    high_packed = (high_quant << 4) & -16
    packed = high_packed + low_packed
    return packed.reshape(experts, input_channels, output_channels // 2).contiguous()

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
        layer.iluvatar_activation_dtype = params_dtype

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
        weight_scale = layer.weight_scale.data.reshape(1, -1).contiguous()
        activation_dtype = getattr(layer, "iluvatar_activation_dtype", None)
        if activation_dtype is not None:
            weight_scale = weight_scale.to(dtype=activation_dtype)
        if bmm_geom is not None:
            layer.weight = Parameter(layer.weight.data.contiguous(), requires_grad=False)
            layer.weight_scale = Parameter(
                weight_scale, requires_grad=False
            )
            layer.use_iluvatar_w8a16_2d = True
            return

        layer.weight = Parameter(layer.weight.data.contiguous(), requires_grad=False)
        layer.weight_scale = Parameter(
            weight_scale, requires_grad=False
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

        weight_scale = layer.weight_scale.reshape(1, -1)
        if weight_scale.dtype != x.dtype:
            weight_scale = weight_scale.to(dtype=x.dtype)
        return w8a16(
            x,
            layer.weight,
            weight_scale,
            group_size=-1,
            format="TN",
            bias=bias,
        )


class IluvatarCompressedTensorsW4A8Int8DynamicMoE(CompressedTensorsMoEScheme):
    _workspace_states = {}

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
        from sglang.srt.environ import envs

        use_nn_graph_layout = (
            envs.SGLANG_ILUVATAR_ENABLE_CUDA_GRAPH.get()
            and envs.SGLANG_ILUVATAR_W4A8_NN_LAYOUT.get()
        )
        layer.w13_weight = Parameter(
            layer.w13_weight.data.contiguous(), requires_grad=False
        )
        layer.w2_weight = Parameter(
            layer.w2_weight.data.contiguous(), requires_grad=False
        )
        if use_nn_graph_layout:
            layer.w13_weight = Parameter(
                _repack_tn_to_nn_int4(layer.w13_weight.data),
                requires_grad=False,
            )
            layer.w2_weight = Parameter(
                _repack_tn_to_nn_int4(layer.w2_weight.data),
                requires_grad=False,
            )
            layer.iluvatar_w4a8_format = "NN"
        else:
            layer.iluvatar_w4a8_format = "TN"
        w13_weight_scale = layer.w13_weight_scale.data.reshape(
            layer.w13_weight_scale.shape[0], -1
        ).contiguous()
        w2_weight_scale = layer.w2_weight_scale.data.reshape(
            layer.w2_weight_scale.shape[0], -1
        ).contiguous()
        if use_nn_graph_layout:
            w13_weight_scale = w13_weight_scale * 18.0
            w2_weight_scale = w2_weight_scale * 18.0
        layer.w13_weight_scale = Parameter(
            w13_weight_scale, requires_grad=False
        )
        layer.w2_weight_scale = Parameter(
            w2_weight_scale, requires_grad=False
        )

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ) -> None:
        self.moe_runner_config = moe_runner_config
        moe_runner_config.layer = layer
        moe_runner_config.runner_backend = None

    def _get_workspace_state(
        self,
        layer: torch.nn.Module,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        output_dtype: torch.dtype,
        persistent: bool = True,
    ) -> dict[str, torch.Tensor]:
        if not persistent:
            return self._create_workspace_state(
                layer, hidden_states, topk_ids, output_dtype
            )

        state_key = (
            tuple(hidden_states.shape),
            tuple(topk_ids.shape),
            hidden_states.device.index,
            output_dtype,
            tuple(layer.w13_weight.shape),
            tuple(layer.w2_weight.shape),
        )
        state = self._workspace_states.get(state_key)
        if state is not None:
            return state

        state = self._create_workspace_state(
            layer, hidden_states, topk_ids, output_dtype
        )
        type(self)._workspace_states[state_key] = state
        return state

    def _create_workspace_state(
        self,
        layer: torch.nn.Module,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        expanded_rows = topk_ids.numel()
        expanded_hidden_size = hidden_states.shape[-1]
        gemm_format = getattr(layer, "iluvatar_w4a8_format", "TN")
        if gemm_format == "NN":
            w13_output_size = layer.w13_weight.shape[-1] * 2
            expert_output_size = layer.w2_weight.shape[-1] * 2
        else:
            w13_output_size = layer.w13_weight.shape[1]
            expert_output_size = layer.w2_weight.shape[1]
        w13_intermediate_size = w13_output_size // 2
        device = hidden_states.device
        state = {
            'src_to_dst': topk_ids.new_empty((expanded_rows,)),
            'dst_to_src': topk_ids.new_empty((expanded_rows,)),
            'expert_sizes': topk_ids.new_empty((layer.w13_weight.shape[0],)),
            'expanded_hidden': torch.empty(
                (expanded_rows, expanded_hidden_size),
                dtype=torch.int8,
                device=device,
            ),
            'input_scales': torch.empty(
                (expanded_rows,), dtype=torch.float32, device=device
            ),
            'intermediate': torch.empty(
                (expanded_rows, w13_output_size),
                dtype=torch.bfloat16,
                device=device,
            ),
            'intermediate_q': torch.empty(
                (expanded_rows, w13_intermediate_size),
                dtype=torch.int8,
                device=device,
            ),
            'intermediate_scales': torch.empty(
                (expanded_rows,), dtype=torch.float32, device=device
            ),
            'token_rows': torch.empty(
                (expanded_rows, expert_output_size),
                dtype=torch.bfloat16,
                device=device,
            ),
            'output': torch.empty(
                tuple(hidden_states.shape), dtype=output_dtype, device=device
            ),
        }
        return state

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
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode,
        )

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
            valid_slots, topk_ids, 0
        )
        safe_topk_weights = torch.where(
            valid_slots, topk_weights, 0.0
        )
        gemm_format = getattr(layer, 'iluvatar_w4a8_format', 'TN')
        gemm_version = 1 if gemm_format == 'NN' else 2
        device_workspace = gemm_format == 'NN' and hidden_states.is_cuda
        persistent_workspace = get_is_capture_mode() and hidden_states.is_cuda
        workspace_state = None
        if persistent_workspace or device_workspace:
            workspace_state = self._get_workspace_state(
                layer,
                hidden_states,
                topk_ids,
                original_dtype,
                persistent=persistent_workspace,
            )
        capture_graph = get_is_capture_mode() and workspace_state is not None
        device_gemm = capture_graph or device_workspace

        if workspace_state is not None:
            src_to_dst, dst_to_src, expert_sizes, _ = moe_compute_token_index(
                safe_topk_ids,
                num_experts,
                src_dst=workspace_state['src_to_dst'],
                dst_src=workspace_state['dst_to_src'],
                expert_sizes_gpu=workspace_state['expert_sizes'],
                expert_sizes_cpu=None,
            )
            expanded_rows = topk_ids.numel()
        else:
            src_to_dst, dst_to_src, expert_sizes_gpu, _ = moe_compute_token_index(
                safe_topk_ids,
                num_experts,
            )
            expert_sizes_cpu = expert_sizes_gpu.cpu()
            expanded_rows = topk_ids.numel()
            expert_sizes = expert_sizes_cpu

        if gemm_format == "NN":
            w13_input_size = layer.w13_weight.shape[1]
            w2_input_size = layer.w2_weight.shape[1]
            w13_scale_output_size = layer.w13_weight.shape[-1] * 2
            w2_scale_output_size = layer.w2_weight.shape[-1] * 2
        else:
            w13_input_size = layer.w13_weight.shape[-1] * 2
            w2_input_size = layer.w2_weight.shape[-1] * 2
            w13_scale_output_size = layer.w13_weight.shape[1]
            w2_scale_output_size = layer.w2_weight.shape[1]
        if layer.w13_weight_scale.shape[-1] != w13_scale_output_size:
            raise ValueError(
                "Iluvatar W4A8 w13 scale shape "
                f"{tuple(layer.w13_weight_scale.shape)} does not match kernel layout"
            )
        if layer.w2_weight_scale.shape[-1] != w2_scale_output_size:
            raise ValueError(
                "Iluvatar W4A8 w2 scale shape "
                f"{tuple(layer.w2_weight_scale.shape)} does not match kernel layout"
            )
        if w13_input_size != hidden_states.shape[-1]:
            raise ValueError(
                "Iluvatar W4A8 w13 K dimension does not match hidden_states"
            )
        expand_kwargs = (
            {
                'i8_output': workspace_state['expanded_hidden'],
                'output_scales': workspace_state['input_scales'],
            }
            if workspace_state is not None
            else {}
        )
        expanded_hidden, input_scales = moe_expand_input_dynamic_scaled_int8(
            hidden_states,
            dst_to_src,
            expanded_rows,
            topk,
            **expand_kwargs,
        )
        intermediate = moe_w4a8_group_gemm(
            expanded_hidden,
            layer.w13_weight,
            input_scales,
            layer.w13_weight_scale,
            torch.bfloat16,
            expert_sizes,
            format=gemm_format,
            version=gemm_version,
            group_size=-1,
            output=(
                workspace_state['intermediate']
                if workspace_state is not None
                else None
            ),
            enable_cuda_graph=device_gemm,
        )
        activation_kwargs = (
            {
                'i8_output': workspace_state['intermediate_q'],
                'output_scales': workspace_state['intermediate_scales'],
            }
            if workspace_state is not None
            else {}
        )
        intermediate_q, intermediate_scales = activation_dynamic_scaled_int8(
            intermediate,
            act_type="swiglu",
            limit=getattr(self.moe_runner_config, "swiglu_limit", None),
            **activation_kwargs,
        )
        if w2_input_size != intermediate_q.shape[-1]:
            raise ValueError(
                "Iluvatar W4A8 w2 K dimension does not match intermediate states"
            )
        token_rows = moe_w4a8_group_gemm(
            intermediate_q,
            layer.w2_weight,
            intermediate_scales,
            layer.w2_weight_scale,
            torch.bfloat16,
            expert_sizes,
            format=gemm_format,
            version=gemm_version,
            group_size=-1,
            output=(
                workspace_state['token_rows']
                if workspace_state is not None
                else None
            ),
            enable_cuda_graph=device_gemm,
            dst_to_src=dst_to_src if device_gemm else None,
        )

        if workspace_state is not None:
            token_rows.masked_fill_((~valid_slots).reshape(-1, 1), 0.0)
            token_rows = token_rows.view(hidden_states.shape[0], topk, -1)
            if safe_topk_weights.dtype != torch.float32:
                safe_topk_weights = safe_topk_weights.to(dtype=torch.float32)
            output = moe_output_reduce_sum(
                token_rows,
                safe_topk_weights,
                output=workspace_state['output'],
            )
            return StandardCombineInput(output)

        token_rows = token_rows[src_to_dst.clamp(min=0)]
        token_rows = token_rows.masked_fill(
            (~valid_slots).reshape(-1, 1), 0.0
        )
        token_rows = token_rows.reshape(hidden_states.shape[0], topk, -1)
        if safe_topk_weights.dtype != torch.float32:
            safe_topk_weights = safe_topk_weights.to(dtype=torch.float32)
        output = moe_output_reduce_sum(
            token_rows,
            safe_topk_weights,
        )
        if output.dtype != original_dtype:
            output = output.to(dtype=original_dtype)
        return StandardCombineInput(output)
