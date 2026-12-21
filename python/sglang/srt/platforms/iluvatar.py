"""Iluvatar CoreX platform backed by the CUDA-compatible torch runtime."""

from sglang.srt.platforms.cuda import CudaDeviceMixin
from sglang.srt.platforms.device_mixin import PlatformEnum
from sglang.srt.platforms.interface import PlatformCapabilities, SRTPlatform
from sglang.srt.environ import envs


class IluvatarSRTPlatform(CudaDeviceMixin, SRTPlatform):
    """Iluvatar BI-V150S platform with native ixformer kernels."""

    _enum: PlatformEnum = PlatformEnum.ILUVATAR
    capabilities = PlatformCapabilities(
        supports_triton=False,
        graph_capture=envs.SGLANG_ILUVATAR_ENABLE_CUDA_GRAPH.get(),
        piecewise_graph=False,
        hicache_device_kernels=False,
        supports_pynccl=True,
    )

    def get_default_attention_backend(self) -> str:
        return "dsv4"
