# `ac72-debug-stability-port` 代码讲解

## 0.0 每个合入的目的速览

| Commit | 目的 | 为什么要加 / 关键点 |
| --- | --- | --- |
| `35b769a9` | 打开实验性的跨机 DSA CP | 上游默认只允许 `tp_size <= 8`，16 卡跨机 prefill CP 会被启动参数挡住；新增 `SGLANG_ALLOW_CROSS_MACHINE_CP=1`，让这条路径显式 opt-in，同时保留警告和默认保护。 |
| `9446e1b7` | 让 no-CE copy 支持 GLM shared-expert 数量 | GLM 的 shared-expert 数量会让 expert count 列表长度不落在 kernel 支持的 32/64/72；先补形状处理，避免直接 `unexpected N`。 |
| `0381e300` | 回到 legacy no-CE fallback 语义 | `unexpected N` 本质是 kernel 支持长度不匹配，不是业务错误；这里改成优先走 kernel，失败后一次性切到普通 pinned-memory H2D copy，行为更稳。 |
| `8082b678` | 修 EAGLE/MTP 的 DP attention 兼容 | DP padding 和 idle request 会让不同 rank 的 batch shape、top-k 输入和 graph/eager 决策不一致；这里补 idle top-k 占位、裁剪 padding，并把 draft 输出 slice 回 local token。 |
| `5a485522` | 同步 decode 的 WAR barrier | overlap scheduler 里上一轮 forward 还在读共享 buffer，下一轮 planning 已经开始写；把 barrier 提前到 `get_next_batch` 之前，保证 write-after-read 顺序。 |
| `eee1cf17` | 区分 logical 和 device KV 容量 | HiSparse 原来容易把 host-backed logical 容量和 GPU hot buffer 混算；让 `MemoryPoolConfig` 同时带 `max_total_num_tokens` 和 `hisparse_device_num_tokens`。 |
| `7b9481c4` | 为 hot buffer 补 page padding | speculative verify 需要 per-request tail scratch；旧公式漏了这一页，容易在运行时超出 hot buffer，改成 `(device_buffer_size + page_size)`。 |
| `ac72bbde` | 对齐 PD 的 state page size | prefill 和 decode 实际 pool page size 可能不同，尤其是 SWA state；transfer payload 改为从真实 pool 读取 page size，避免错页。 |
| `5d36297d` | 实现 target-only HiSparse + MTP | 这是主功能合入：target 用 sparse KV，draft 用 dense KV，PD 传 target/draft 两套 pointer/index，并把 HiSparse 生命周期接入 scheduler。 |
| `ff922320` | fake disaggregation 接受 draft index | fake connector 如果只接受 target index，就不能测 target/draft 双地址空间的 wire contract；补上 draft index 参数，让单测和真实路径一致。 |
| `e1aff2de` | 暴露 draft pool 给 prefill scheduler | prefill 发 KV 时必须知道 draft KV index；把 `draft_token_to_kv_pool` 挂到 scheduler，避免只能传 target、漏传 draft。 |
| `31984ea1` | 稳定 target-only HiSparse MTP decode | spec verify 不能复用普通 HiSparse swap/finalize；新增 `HiSparseSpecLayout`、CUDA/JIT kernel、DP graph vote 和 real request count。 |
| `00e1097e` | speculative extension 只占 logical slot | 如果 draft/verify token 提前占 device hot buffer，会造成 hot buffer 早耗尽；改成 `alloc_logical_only()`，只更新 logical mapping 和 `req_to_token`。 |
| `30b187ec` | 修 Ninja 的输出路径转义 | link rule 里手工加引号会和 Ninja 自己的 escaping 叠加，模板名带 `<656>` 时会生成带引号的文件名；去掉手工引号。 |
| `fda2a46c` | 同步 Mooncake early transfer | early send 可能在 producer 还没写完 KV 时启动传输；给 `TransferKVChunk` 加 `wait_event`，worker 发送前先 synchronize。 |
| `5ea0f1ca` | 保持 EAGLE DP graph metadata 一致 | draft 和 target 可能用不同 MoE A2A backend，需要的 token count 表示不同；新增 draft global token count 和 `cuda_graph_compatible`。 |
| `28dcbd8d` | 修 MTP graph 的两个疑点 | TopK v2 的 PDL wait 会让短路径被长路径拖住，FA3 padded metadata 也可能不一致；分别调整 PDL 等待点和裁剪 padded metadata。 |
| `d735ac97` | 稳定 MTP graph 同步 | padded CPU token count 丢失会导致 DP buffer 长度不一致；保存 `global_num_tokens_padded_cpu`，并避免把同一个 `seq_lens` tensor 再拷回造成 CPU 同步。 |
| `b7e01ec7` | 稳定 CP MTP 和 benchmark | 这里修四个独立问题：prefill WAR barrier 位置、CP padding 进入 MoE dispatch、parked prefill slot 不释放、stream benchmark 把 usage-only chunk 当失败。 |
| `964e053f` | 稳定 CP MTP 长上下文 | 长 prompt 下 DP rank 会混合 prefill/verify，Mooncake staging 也会在失败路径漏减；引入 `DPSpecPrefillCoordinationPlan` 并修正 staging counter。 |
| `7bd5c7c7` | 预留 HiSparse transfer hot buffer | PD transfer 和 decode admission 会争同一批 hot buffer；新增 `transfer_reserve_buffers`，分配时多留，admission 时扣掉。 |
| `a26d39b9` | 让 MTP rank 留在 graph path | 缺 DSA topk seed 的 rank 会退 eager，其他 rank 走 graph，造成 rank divergence；改成填 zero seed，所有 rank 统一走 graph。 |

本文面向了解推理引擎基本概念、但不熟悉这个分支的读者。

## 0. 阅读范围

- 仓库：`https://github.com/pagoda-inference/sglang`
- 远端分支：`origin/ac72-debug-stability-port`
- 本地核对分支：`ac72-debug-stability-port-32527`
- 起始提交：`35b769a9edc7c659cda3bc3e77bd57e89d552931`
- 截止提交：`a26d39b93725ada584489141b940f288ba090f93`
- 提交数量：从 `35b769a9`（含）到 `a26d39b9` 共 **22 个提交**
- 整体 diff：`74 files changed, 6306 insertions(+), 337 deletions(-)`

这批改动的目标不是重写 SGLang，而是在 GLM/DeepSeek DSA、PD disaggregation、MTP speculative decoding 和 HiSparse KV 管理的组合场景下，把长上下文、大 batch、多机 DP/CP 的稳定性跑通。

可以把它理解为一条工程演进线：

1. 打开跨机 DSA CP 的实验入口。
2. 修 GLM MoE 和 EAGLE/DP 的基础兼容问题。
3. 重构 HiSparse 的 logical KV 与 device hot buffer 容量模型。
4. 让 target-only HiSparse 和 MTP/PD disaggregation 可以组合。
5. 修 DP graph、Mooncake transfer、CP padding 的 rank divergence 和同步问题。
6. 为 PD transfer 预留 hot buffer，避免 decode admission 和 KV transfer 争抢 device buffer。

---

# 第一部分：大纲、代码框架与合入对应关系

## 0.1 功能主线与合入对照

| 功能主线 | 相关合入 | 主要代码位置 | 目的 |
| --- | --- | --- | --- |
| 跨机 DSA CP | `35b769a9` | `server_args.py`、`arg_groups/overrides.py`、`arg_groups/deepseek_v4_hook.py` | 打开 `tp_size > 8` 的实验入口，同时保留默认安全保护 |
| GLM MoE no-CE copy | `9446e1b7`、`0381e300` | `layers/moe/moe_runner/deep_gemm.py` | 支持 GLM shared-expert 数量，并保留 legacy fallback |
| EAGLE / MTP DP attention | `8082b678`、`5a485522` | `speculative/`、`layers/attention/`、`scheduler_components/dp_attn.py` | 修 DP padding、idle top-k、draft 输出和 WAR barrier |
| HiSparse logical/hot 容量 | `eee1cf17`、`7b9481c4`、`ac72bbde` | `pool_configurator.py`、`kv_cache_configurator.py`、`hisparse_memory_pool.py`、`disaggregation/` | 拆分 logical/device 容量、补 page padding、对齐 PD page |
| target-only HiSparse + MTP | `5d36297d`、`ff922320`、`e1aff2de`、`31984ea1`、`00e1097e` | `hisparse_coordinator.py`、`hisparse_spec.py`、`mooncake/conn.py`、`mem_cache/allocation.py` | target sparse + draft dense + logical-only speculative extension |
| Mooncake / PD transfer | `fda2a46c`、`b7e01ec7`、`964e053f`、`7bd5c7c7` | `disaggregation/mooncake/`、`disaggregation/`、`pool_configurator.py`、`decode.py` | wait event、CP padding、DP coordination、transfer hot buffer 预留 |
| DP graph / DSA kernel | `5ea0f1ca`、`28dcbd8d`、`d735ac97`、`a26d39b9` | `eagle_worker_v2.py`、`dp_attn.py`、`topk_v2.cuh`、`dsa_backend.py` | graph metadata、PDL、padded metadata、rank 一致性 |
| JIT 与 benchmark | `30b187ec`、`b7e01ec7` | `kernels/jit/utils/compile/ninja.py`、`benchmark/serving.py` | Ninja 路径转义、streaming usage-only chunk |

这张表是本文的“导航地图”：后面第三部分的逐项讲解，就是按这些主线展开的。

## 1. 这个分支在解决什么问题

这批代码围绕四个关键组合：

1. **DSA / MLA 长上下文 prefill**：用 context parallel 把长序列 prefill 分摊到更多 rank。
2. **PD disaggregation**：prefill 与 decode 分离，Mooncake/IB 把 KV 从 prefill 传给 decode。
3. **MTP / EAGLE speculative decoding**：draft model 先预测多个 token，target verify 后一次接受多个 token。
4. **HiSparse hierarchical KV**：target 的长上下文 KV 不全驻留 GPU，只把 top-k hot token 放在 device hot buffer，其余由 host pool 承载，需要时 swap-in。

难点在于：四个功能各自有不同的 batch 形状、内存布局、通信路径和 CUDA graph 约束。组合以后，只要不同 DP rank 对 batch shape、graph admission、KV page、transfer 状态的理解不一致，就会出现挂死、KV 错位、显存误算或性能塌陷。

因此本分支的主旋律是：

- 把“逻辑容量”和“物理驻留容量”拆开。
- 把 target KV 与 draft KV 的地址空间拆开。
- 把 PD transfer 与 decode admission 的资源隔离。
- 让所有 DP rank 对 graph/eager 路径做同一个决定。
- 把异步 transfer、backup、swap-in 的同步点放在正确位置。

## 2. SGLang 代码框架和本分支涉及位置

| 层级 | 主要代码位置 | 本分支相关功能 |
| --- | --- | --- |
| CLI / 参数解析 | `python/sglang/srt/server_args.py`、`python/sglang/srt/arg_groups/` | HiSparse、MTP、CP 参数，模型 hook，实验开关 |
| Scheduler | `python/sglang/srt/managers/scheduler.py`、`schedule_batch.py`、`scheduler_components/dp_attn.py` | 请求排队、batch 构造、DP attention 同步、HiSparse staging/decode batch |
| ModelRunner | `python/sglang/srt/model_executor/model_runner.py`、`forward_batch_info.py`、`runner/` | pool 初始化、HiSparse coordinator 挂载、forward metadata、graph/eager 选择 |
| Memory pool | `python/sglang/srt/mem_cache/`、`python/sglang/srt/model_executor/pool_configurator.py` | logical KV、device hot buffer、host pool、draft pool、page alignment |
| Attention | `python/sglang/srt/layers/attention/dsa_backend.py`、`dsa/` | DSA top-k、sparse attention、DP padding、HiSparse swap-in |
| Context parallel | `python/sglang/srt/layers/cp/`、`communicator.py` | DSA CP split、MoE dispatch 的有效 token 数 |
| MoE | `python/sglang/srt/layers/moe/moe_runner/deep_gemm.py` | GLM shared expert count 的 no-CE copy fallback |
| PD disaggregation | `python/sglang/srt/disaggregation/` | prefill/decode 队列、bootstrap、Mooncake transfer、WAR barrier |
| Speculative | `python/sglang/srt/speculative/` | EAGLE draft/verify、draft KV、DP coordination、graph compatibility |
| CUDA kernel / JIT | `python/sglang/kernels/` | HiSparse spec kernel、TopK v2、Ninja 构建转义 |
| Benchmark | `python/sglang/benchmark/serving.py` | streaming usage-only chunk 处理 |
| Tests | `test/registered/` | 参数校验、DP padding、HiSparse sizing、Mooncake wire、graph admission、JIT |

## 3. 一个请求在这个分支中的关键路径

1. `sglang.launch_server` 解析 `ServerArgs`。
2. `arg_groups` 的 model、HiSparse、speculative、PD hook 做合法性和默认值推导。
3. Scheduler 根据 `disaggregation_mode` 选择 prefill 或 decode mixin。
4. ModelRunner 创建 attention backend、memory pool、CUDA graph 和 speculative worker。
5. Prefill 完成 chunked prefill，产生 KV，并把 KV chunk 交给 Mooncake sender。
6. Decode 侧 bootstrap、prealloc、接收 transfer，然后把请求放入 running batch。
7. MTP worker 先跑 draft，再跑 target verify。
8. HiSparse coordinator 管理 device hot buffer、host pool、swap-in、backup 和 speculative verify。
9. DP attention 层在所有 rank 上同步 batch shape 和 graph/eager 决策。
10. 请求结束后释放 request slot、logical slot、host slot 和 hot buffer。

## 4. HiSparse 在内存模型中的位置

HiSparse 的核心是把两个概念分开：

- **logical capacity**：请求理论上可以引用多少 token，对应 logical index / mapping。
- **device hot capacity**：当前有多少 token 的 KV 真正驻留在 GPU hot buffer。

关键代码：

- `DefaultPoolConfigurator.calculate_pool_sizes()`：`python/sglang/srt/model_executor/pool_configurator.py`
- `HiSparseDSATokenToKVPool`：`python/sglang/srt/mem_cache/hisparse_memory_pool.py`
- `HiSparseCoordinator`：`python/sglang/srt/managers/hisparse_coordinator.py`
- `HiSparseSpecLayout`：`python/sglang/srt/mem_cache/hisparse_spec.py`

当前容量模型可以概括为：

```text
hot_buffer_requests = max_running_requests / attn_dp_size
                      + transfer_reserve_buffers

hot_tokens = (device_buffer_size + page_size)
             * hot_buffer_requests
```

其中：

- `device_buffer_size`：每个请求 hot buffer 的基础槽位。
- `+ page_size`：speculative verify / tail scratch 的额外页。
- `transfer_reserve_buffers`：专门留给 PD transfer 的 hot buffer 数，不参与 decode 正常 admission。

真实实现位于 `pool_configurator.py`：

```python
# python/sglang/srt/model_executor/pool_configurator.py
self._hisparse_hot_buffer_requests = (
    self._hisparse_max_running_requests
    + self._hisparse_transfer_reserve_buffers
)

hot_tokens = (
    self._hisparse_device_buffer_size + page_size
) * self._hisparse_hot_buffer_requests
hot_tokens = ceil_align(hot_tokens, page_size)

return MemoryPoolConfig(
    max_total_num_tokens=max_total_num_tokens,
    hisparse_device_num_tokens=hot_tokens,
)
```

`HiSparseDSATokenToKVPool` 则把 `size` 和 `logical_size` 分开：

```python
# python/sglang/srt/mem_cache/hisparse_memory_pool.py
if logical_size is None:
    logical_size = size * host_to_device_ratio
self.logical_size = logical_size
```

logical capacity 由两部分约束取小：

- GPU 剩余空间能容纳多少 logical/index/draft 状态。
- host pool 按 `host_to_device_ratio` 能承载多少 main KV。

这解释了为什么 HiSparse 打开后最大上下文不一定变大：GPU 上虽然 main KV 变成 host-backed，但 hot buffer、indexer、dense draft KV、spec state 都仍要占显存。

## 5. MTP 与 HiSparse 的组合方式

“target-only HiSparse with MTP disaggregation”不是让 draft 和 target 共用一个 HiSparse pool，而是：

- target model 使用 HiSparse sparse KV。
- MTP draft model 使用 dense draft KV。
- 两者有独立地址空间和独立 Mooncake pointer/index。
- decode 侧 target verify 使用 HiSparse swap-in。
- speculative extension 只增加 logical KV 长度，不额外消耗 device hot buffer。

设计意义：

1. 保留 target 的长上下文显存收益。
2. 避免 draft KV 参与复杂 sparse mapping。
3. 让 Mooncake 分别传 target KV 和 draft KV。
4. 让 verify token 使用独立 tail scratch，而不是污染 hot buffer 主区域。

target verify 的生命周期入口：

```python
# python/sglang/srt/layers/attention/dsa_backend.py
num_tokens = forward_batch.batch_size * coordinator.spec_layout.verify_width
coordinator.prepare_speculative_verify(
    req_pool_indices=forward_batch.req_pool_indices,
    prefix_lens=forward_batch.seq_lens,
    compressed_out_locs=forward_batch.out_cache_loc[:num_tokens],
)

page_table = coordinator.swap_in_speculative_pages(
    req_pool_indices=forward_batch.req_pool_indices,
    compressed_seq_lens=self.forward_metadata.dsa_seqlens_expanded[:num_rows],
    top_k_result=topk_indices[:num_rows].contiguous(),
    layer_id=layer_id,
)
```

verify 结束后按 `accept_lens` 提交：

```python
# python/sglang/srt/speculative/eagle_worker_common.py
coordinator.finalize_speculative_verify(
    req_pool_indices=batch.req_pool_indices,
    prefix_lens=batch.seq_lens,
    commit_lens=accept_lens,
)
```

speculative extension 只分配 logical slot：

```python
# python/sglang/srt/mem_cache/allocation.py
if hasattr(allocator, 'alloc_logical_only'):
    out_cache_loc = allocator.alloc_logical_only(
        prefix_lens=cur_kv_lens,
        prefix_lens_cpu=cur_kv_lens_cpu,
        seq_lens=nxt_kv_lens,
        seq_lens_cpu=nxt_kv_lens_cpu,
        last_loc=last_loc,
        extend_num_tokens=num_needed_tokens,
    )
```

## 6. PD transfer 与 DP graph 的稳定性关键

本分支多次修复同一类问题：**不同 rank 走了不同路径**。

典型例子：

- 一个 rank 可以进 CUDA graph，另一个 rank 因缺少 DSA topk seed 退回 eager。
- 一个 rank 的 padded token 数和另一个 rank 不一致。
- prefill rank 的 early KV transfer 还没写完，decode 已经开始读。
- CP padding 被 MoE dispatch 当成有效 token。
- Mooncake transfer 正在占用 hot buffer，decode admission 又把同一批 buffer 分给新请求。

共同解法：

- scheduler 层先做全局一致决策。
- batch metadata 保存全局 token 数和 draft token 数。
- transfer chunk 携带 producer wait event。
- decode admission 预留 transfer buffer。
- graph replay 填统一 placeholder seed，而不是让缺 seed 的 rank 单独 eager。

---

# 第二部分：核心设计详解

## A. Cross-machine DSA CP

### 目标

允许 DSA 模型在 `tp_size > 8` 时做跨机 prefill context parallel，例如两台 8 卡机器组成 `tp_size=16`。

### 代码入口

- `python/sglang/srt/server_args.py`
- `python/sglang/srt/arg_groups/overrides.py`
- `python/sglang/srt/arg_groups/deepseek_v4_hook.py`
- `python/sglang/srt/environ.py`
- `AGENTS.cross-machine-cp.md`
- `test/registered/unit/server_args/test_cross_machine_cp.py`

### 行为

默认仍然禁止跨机 CP，因为精度不保证。只有显式设置：

```text
SGLANG_ALLOW_CROSS_MACHINE_CP=1
```

才允许 `tp_size > 8`，并输出 experimental warning。

```python
# python/sglang/srt/server_args.py
if tp_size <= 8:
    return
if not envs.SGLANG_ALLOW_CROSS_MACHINE_CP.get():
    raise ValueError(CROSS_MACHINE_CP_ERROR)
```

### 讲解重点

- 这是一个安全开关，不是宣称跨机 CP 已达到生产级精度。
- `interleave` 映射到 legacy `round-robin-split`。
- `zigzag` 映射到 legacy `in-seq-split`。
- DSA CP 会推导 `attn_cp_size = tp_size / dp_size`。

## B. HiSparse logical/hot 双层 KV

### 逻辑结构

HiSparse 将 KV 分为：

1. **host pool**：承载完整或压缩后的 main KV。
2. **device hot buffer**：每个请求保留 top-k / recent / speculative scratch 相关槽位。
3. **logical index**：描述 full logical token 到 device hot slot 的映射。
4. **draft dense pool**：MTP draft KV 使用独立 dense pool。

### 关键公式

`hot_tokens` 不只是 `device_buffer_size * requests`，而是每请求额外保留一页：

```text
(device_buffer_size + page_size) * hot_buffer_requests
```

这页用于 speculative verify tail：

```text
[hot buffer][canonical slot][speculative slots][scratch]
```

对应 `HiSparseSpecLayout`：


- `hot_slots`：普通 swap-in/out 区域。
- `canonical_slots`：verify 使用的固定槽位。
- `speculative_slots`：draft token 需要的槽位。
- `scratch_slots`：多步 verify / transfer 的临时区域。

```python
# python/sglang/srt/mem_cache/hisparse_spec.py
@dataclass(frozen=True)
class HiSparseSpecLayout:
    canonical_slots: ClassVar[int] = 1
    hot_slots: int
    tail_capacity_slots: int
    compress_ratio: int
    verify_width: int
    top_k: int

    @property
    def speculative_slots(self) -> int:
        return (self.verify_width + self.compress_ratio - 1) // self.compress_ratio

    @property
    def scratch_slots(self) -> int:
        return self.tail_capacity_slots - self.canonical_slots - self.speculative_slots
```

### 为什么重要

如果只按 `device_buffer_size` 预算，实际运行时 `padded_buffer_size = device_buffer_size + page_size` 会超出分配，导致 hot buffer 耗尽或 mapping 越界。

## C. target-only HiSparse + MTP

### 传输拆分

Mooncake 侧把 target 和 draft 的 pointer/index 空间分开：

- target KV：`kv_data_ptrs` / `prefill_kv_indices` / `dst_kv_indices`
- draft KV：`draft_kv_data_ptr_count` / `prefill_draft_kv_indices` / `dst_draft_kv_indices`

这样 Mooncake 不会把 draft index 解释成 target pool index。




### Speculative verify 流程

`HiSparseCoordinator` 中的关键阶段：

1. `prepare_speculative_verify`
2. `swap_in_speculative_pages`
3. target verify
4. `finalize_speculative_verify`
5. `transfer_hisparse_spec_finalize`
6. `complete_hisparse_spec_finalize`

新增 CUDA/JIT kernel 位于：

- `python/sglang/kernels/jit/csrc/kvcacheio/hisparse_spec.cuh`
- `python/sglang/kernels/jit/csrc/kvcacheio/hisparse_transfer.cuh`
- `python/sglang/kernels/ops/kvcache/hisparse_spec.py`

### 逻辑-only speculative extension

MTP verify 会让请求 logical KV 长度增长，但这些 token 不应该提前消耗 device hot buffer。`alloc_logical_only()` 只分配 logical slot，并更新 `req_to_token`，等待 swap/finalize 逻辑再决定 device 侧如何处理。

这避免了：

- hot buffer 被 speculative token 提前耗尽。
- verify 之后未接受的 token 造成 device buffer 泄漏。
- decode admission 和 speculative extension 互相挤压。

## D. DP attention + MTP graph 一致性

DP attention 下，不同 rank 的本地 batch 可能不同，但 MoE/通信/CUDA graph 需要统一 metadata。

本分支引入或强化了：

- `draft_global_num_tokens`
- `draft_global_num_tokens_for_logprob`
- `cuda_graph_compatible`
- `global_num_tokens_padded_cpu`
- `force_disable_draft_cuda_graph`
- `DPSpecPrefillCoordinationPlan`

核心思想：

1. draft model 和 target model 可能使用不同 MoE A2A backend，因此需要不同的 token count 表达。
2. graph admission 必须全局一致，不能某 rank 单独 eager。
3. mixed prefill/verify 的 DP rank 必须通过 coordination plan 得到一致的 phase token 数。

```python
# eagle_worker_v2.py
draft_input.dsa_topk_indices = torch.zeros(
    (num_tokens, self.dsa_index_topk),
    dtype=torch.int32,
    device=draft_input.hidden_states.device,
)
```

## E. Mooncake transfer 同步

Mooncake 传输的问题不只是带宽，还包括异步顺序：

- prefill 侧可能提前开始发送 cached prefix KV。
- KV producer 还没完成写。
- decode 侧开始读 transfer 后的 KV。
- request 失败后 staging counter 没有正确清理。
- early transfer chunk 与后续 chunk 的状态不一致。

修复方式：

- `TransferKVChunk` 携带 `wait_event`。
- Mooncake worker 在真正发送前 `wait_event.synchronize()`。
- staging outstanding 在进入 worker 前先计数，避免 request 失败路径漏减。
- wait event 只等待一次，随后清空，避免重复等待。
- CP 场景默认关闭 cached-prefix early send，用户可显式覆盖。

```python
# prefill.py / mooncake/conn.py
ev.record(self.forward_stream)
kv_chunk.wait_event.synchronize()
```

## F. transfer hot buffer 预留

新增参数：

```json
{"transfer_reserve_buffers": 1}
```

它做两件事：

1. **扩大 hot buffer 分配**：`hot_buffer_requests` 增加预留数量。
2. **decode admission 扣减**：`DecodePreallocQueue` 计算可 admission 的请求数时减去这个数量。

```python
# python/sglang/srt/disaggregation/decode.py
budget = hisparse_avail // padded_buffer_size - transfer_reserve_buffers
```

因此这些 buffer 只服务于正在进入 decode 的 PD transfer，不会被 running decode 请求占满。

这解决的是大 batch 下的资源竞争：transfer 需要临时 device hot buffer，如果 decode 已经把 hot buffer 全部用完，新请求只能等待，甚至出现卡住或超时。

---

# 第三部分：按功能与合入逐项讲解

> 下面按 Git `--reverse` 的拓扑顺序列出。日期顺序和拓扑顺序不完全一致，这是正常的历史合入现象。

## 1. Cross-machine DSA CP

| Commit | 主题 | 关键位置 | 讲解内容 |
| --- | --- | --- | --- |
| `35b769a9edc7c659cda3bc3e77bd57e89d552931` | Allow experimental cross-machine DSA CP | `server_args.py`、`arg_groups/`、`AGENTS.cross-machine-cp.md` | 将 `tp_size <= 8` 的硬保护改为 `SGLANG_ALLOW_CROSS_MACHINE_CP=1` 显式开关；默认行为不变；开启后输出实验性警告；补充参数映射和测试。 |

### 为什么需要

GLM/DSA 的 prefill CP 在 16 rank 跨机时可以显著分摊长序列计算，但上游默认只信任单机 CP。这个提交先把入口打开，同时保留安全边界。

## 2. GLM / no-CE MoE copy

| Commit | 主题 | 关键位置 | 讲解内容 |
| --- | --- | --- | --- |
| `9446e1b740229de6cc5c441228d84af47f8b7671` | Support GLM shared-expert counts in no-CE copies | `layers/moe/moe_runner/deep_gemm.py` | 让 `copy_list_to_gpu_no_ce()` 能处理非固定长度列表，初步支持 GLM shared expert 数量。 |
| `0381e30039daee4edc06951948a9fda5ef7867cb` | Match legacy no-CE copy fallback | 同上 | 调整为保留 legacy 语义：优先调用 kernel；遇到 `unexpected N` 后记录能力不可用并回退到 pinned-memory H2D，避免复杂 chunk/pad 引入行为差异。 |

### 最终效果

GLM 的 expert/shared expert 数量不再因为 no-CE copy 的形状限制直接失败；同时当底层 kernel 不支持该形状时，能自动走安全 fallback。

## 3. EAGLE/MTP + DP attention 基础修复

| Commit | 主题 | 关键位置 | 讲解内容 |
| --- | --- | --- | --- |
| `8082b6786dfba3db39aecbb50365190d470a2991` | Port EAGLE MTP DP attention fixes | `speculative/`、`layers/attention/`、`scheduler_components/dp_attn.py`、`disaggregation/decode.py` | 处理 DP padding、idle top-k、draft 输出 slice 到 local token、graph/eager fallback。 |
| `5a485522eab010f842915b769bc99d600ace7b2b` | Keep decode WAR barrier synchronized | `disaggregation/decode.py` | 将 decode WAR barrier 从 batch launch 后移动到下一轮 batch planning 前，保证 planning 时前一轮读写关系已经完成。 |

### 关键问题

DP attention 会给 batch 加 padding。MTP/DSA 若把 padding 行当成真实请求，可能产生不同 rank 的 top-k、graph metadata 或通信数量不一致。

### 修复思路

- idle request 生成占位 top-k，而不是进入完整 indexer。
- attention metadata 按 real batch size trim。
- draft 输出只保留 local token。
- 需要 seed 但缺 seed 的场景先强制 eager，保证所有 rank 行为一致。
- WAR barrier 在 planning 前完成，而不是 launch 后才做。

## 4. HiSparse 容量模型

| Commit | 主题 | 关键位置 | 讲解内容 |
| --- | --- | --- | --- |
| `eee1cf17eed9f4e9dd465fd79354a3b803750ab3` | Separate logical and device KV capacity | `pool_configurator.py`、`kv_cache_configurator.py`、`hisparse_memory_pool.py` | `MemoryPoolConfig` 同时返回 `max_total_num_tokens` 和 `hisparse_device_num_tokens`；pool 中引入 `logical_size`。 |
| `7b9481c49a754649805d8c5f27f0c4756431e1b3` | Reserve hot-buffer page padding | `pool_configurator.py` | 每个请求额外保留一页，匹配 coordinator 的 `padded_buffer_size`。 |
| `ac72bbde639b607b6beb163e4a7bd93250831cc2` | Align PD state page sizes | `disaggregation/prefill.py`、`disaggregation/decode.py` | PD 两侧从实际 KV pool 读取 page size，并区分 SWA state page size，避免用 scheduler page size 生成错误 payload。 |

### 讲解顺序

1. 先解释 logical/device 两个容量。
2. 再解释为什么 `+page_size` 是硬需求。
3. 最后解释 PD payload 必须使用实际 pool 的 page size，而不是启动参数里的通用 page size。

## 5. target-only HiSparse with MTP disaggregation

| Commit | 主题 | 关键位置 | 讲解内容 |
| --- | --- | --- | --- |
| `5d36297d768e2e5d2728ffdd99eaf27378805966` | Support target-only HiSparse with MTP disaggregation | `hisparse_coordinator.py`、`mooncake/conn.py`、`disaggregation/`、`mem_cache/` | 主功能合入：target sparse + draft dense + Mooncake 双地址空间传输 + scheduler 生命周期接入。 |
| `ff922320abd760ad86248336e9995711fdf4d8ce` | Accept draft indices in fake disaggregation | `disaggregation/base/conn.py`、`fake/conn.py` | fake connector 接受 draft KV index，保证本地测试与真实 wire 结构一致。 |
| `e1aff2de5c521928ac68cbf298f1fd3b28665cf1` | Expose draft pool to prefill scheduler | `disaggregation/prefill.py`、`scheduler.py` | prefill scheduler 能取到 `draft_token_to_kv_pool`，发送 KV chunk 时可以同时提供 draft index。 |
| `31984ea1f52d8a7ada093b5142a500ce5614dc76` | Stabilize target-only HiSparse MTP decode | `hisparse_spec.py`、`kvcacheio/`、`hisparse_coordinator.py`、`dsa_backend.py` | 新增 speculative layout、swap/verify/finalize kernel、DP graph vote、real request 数、target-only decode 稳定性。 |
| `00e1097e2ee0bca66fcff62a7ee4a6829f0aaad2` | Keep HiSparse MTP extensions logical-only | `mem_cache/allocation.py` | `alloc_for_spec_decode()` 使用 `alloc_logical_only()`，speculative extension 不提前占用 device hot slot。 |

### 这组合入的重点

1. **Wire contract**：target/draft index 分开传。
2. **Scheduler ownership**：prefill scheduler 能看到 draft pool。
3. **Kernel**：spec verify 需要 swap-in、finalize、transfer 三类专用操作。
4. **内存语义**：verify token 先是 logical extension，只有真正需要驻留时才进入 hot buffer。

## 6. JIT 构建修复

| Commit | 主题 | 关键位置 | 讲解内容 |
| --- | --- | --- | --- |
| `30b187ecdb6eeadbcdec77d188b1d0de2e8158fe` | Let Ninja escape JIT output paths | `kernels/jit/utils/compile/ninja.py` | link rule 中去掉手工引号，让 Ninja 自己做 shell escaping；修复包含 `<656>` 等字符的模板路径。 |

### 典型错误

手工 `" $out "` 会把引号也放进文件名，导致 linker 生成一个带引号的文件，而 loader 按不带引号的路径找模块。

## 7. Mooncake / PD transfer 稳定性

| Commit | 主题 | 关键位置 | 讲解内容 |
| --- | --- | --- | --- |
| `fda2a46c6261cabe9bcad3f65e60470970ee6e67` | Synchronize Mooncake early KV transfers | `mooncake/conn.py`、`pd_disaggregation_hook.py` | transfer chunk 携带 producer wait event；worker 发送前等待；CP 场景默认关闭 cached-prefix early send。 |
| `b7e01ec770a23ce26d96756e98fb023b144cccac` | Stabilize CP MTP and benchmark streaming | `prefill.py`、`cp/`、`benchmark/serving.py` | prefill WAR barrier 前移；CP padding 在 MoE dispatch 前修剪；回收 parked prefill slot；draft graph 强制禁用时保持 eager；stream benchmark 跳过 usage-only chunk。 |
| `964e053f2c515fb6259bb6a651aaeede3127bd10` | Stabilize CP MTP long-context serving | `dp_spec_prefill_coordination.py`、`eagle_worker_v2.py`、`mooncake/conn.py` | 引入 DP spec/prefill coordination plan；修正 Mooncake staging cleanup；长上下文 100k 多轮验证通过。 |
| `7bd5c7c756c707cb1629ae0dcccba9ffa78f928e` | Reserve HiParse transfer hot buffers | `decode.py`、`pool_configurator.py`、`sparsity/factory.py` | 新增 `transfer_reserve_buffers`；hot buffer 分配和 decode admission 同时感知预留。 |

### `b7e01ec7` 的四个独立但相关的点

1. **WAR barrier**：下一轮 planning 前同步。
2. **CP padding**：MoE dispatch 只看 logical/actual token。
3. **prefill slot**：资源耗尽时释放并重排 optimistic request。
4. **benchmark**：usage-only streaming chunk 不再触发 `KeyError`。

## 8. DP graph / DSA kernel 稳定性

| Commit | 主题 | 关键位置 | 讲解内容 |
| --- | --- | --- | --- |
| `5ea0f1caeba97afef5ffa6a2f6a780c559196e9d` | Keep EAGLE DP graph metadata consistent | `schedule_batch.py`、`dp_attn.py`、`eagle_info.py`、`spec_info.py` | 增加 draft global token 数和 `cuda_graph_compatible`，draft 与 target 可用不同 A2A 表达。 |
| `28dcbd8de670bec3c3b643e0183f3e4a793a41da` | Apply unconfirmed MTP graph mitigations | `topk_v2.cuh`、`dsa_topk_backend.py`、`dsa_backend.py` | 调整 TopK v2 PDL wait 和输出模式；FA3 decode 前修剪 padded metadata。提交说明中明确验证结果未完全确认。 |
| `d735ac97bde87534f9e30f6704ecbcebdeb77a7d` | Stabilize MTP graph synchronization | `dp_attention.py`、`forward_batch_info.py`、`scheduler.py` | 保存 padded CPU token count；从 batch 设置 DP buffer；避免把同一 tensor 再拷回造成 CPU 同步；默认关闭 NCCL graph buffer registration。 |
| `a26d39b93725ada584489141b940f288ba090f93` | Keep MTP ranks on graph path | `eagle_worker_v2.py` | 缺 DSA topk seed 时填充 zero seed，保持所有 rank 都走 graph，而不是让某个 rank 退 eager。 |

### `a26d39b9` 的关键转变

早期策略是“缺 seed 就 eager”。但 DP 场景下只有部分 rank 缺 seed 时，eager/graph 分裂本身就是新的死锁来源。

最终策略改为：

```text
如果 seed 缺失，构造一个 shape/dtype/device 正确的 zero seed
所有 rank 保持在同一条 graph path
```

这是一个明确的 rank divergence 修复，不只是性能优化。

---

# 第四部分：提交总表

| # | Commit | 日期 | 主题 |
| --- | --- | --- | --- |
| 1 | `35b769a9edc7c659cda3bc3e77bd57e89d552931` | 2026-07-13 | Allow experimental cross-machine DSA CP |
| 2 | `9446e1b740229de6cc5c441228d84af47f8b7671` | 2026-09-03 | Support GLM shared-expert counts in no-CE copies |
| 3 | `0381e30039daee4edc06951948a9fda5ef7867cb` | 2026-09-03 | Match legacy no-CE copy fallback |
| 4 | `8082b6786dfba3db39aecbb50365190d470a2991` | 2026-09-04 | Port EAGLE MTP DP attention fixes |
| 5 | `5a485522eab010f842915b769bc99d600ace7b2b` | 2026-09-07 | Keep decode WAR barrier synchronized |
| 6 | `eee1cf17eed9f4e9dd465fd79354a3b803750ab3` | 2026-09-08 | Separate logical and device KV capacity |
| 7 | `7b9481c49a754649805d8c5f27f0c4756431e1b3` | 2026-09-08 | Reserve hot-buffer page padding |
| 8 | `ac72bbde639b607b6beb163e4a7bd93250831cc2` | 2026-09-15 | Align PD state page sizes |
| 9 | `5d36297d768e2e5d2728ffdd99eaf27378805966` | 2026-09-21 | Support target-only HiSparse with MTP disaggregation |
| 10 | `ff922320abd760ad86248336e9995711fdf4d8ce` | 2026-09-21 | Accept draft indices in fake disaggregation |
| 11 | `e1aff2de5c521928ac68cbf298f1fd3b28665cf1` | 2026-09-21 | Expose draft pool to prefill scheduler |
| 12 | `31984ea1f52d8a7ada093b5142a500ce5614dc76` | 2026-09-23 | Stabilize target-only HiSparse MTP decode |
| 13 | `00e1097e2ee0bca66fcff62a7ee4a6829f0aaad2` | 2026-09-23 | Keep HiSparse MTP extensions logical-only |
| 14 | `30b187ecdb6eeadbcdec77d188b1d0de2e8158fe` | 2026-10-28 | Let Ninja escape JIT output paths |
| 15 | `fda2a46c6261cabe9bcad3f65e60470970ee6e67` | 2026-09-21 | Synchronize Mooncake early KV transfers |
| 16 | `5ea0f1caeba97afef5ffa6a2f6a780c559196e9d` | 2026-10-08 | Keep EAGLE DP graph metadata consistent |
| 17 | `28dcbd8de670bec3c3b643e0183f3e4a793a41da` | 2026-10-08 | Apply unconfirmed MTP graph mitigations |
| 18 | `d735ac97bde87534f9e30f6704ecbcebdeb77a7d` | 2026-10-10 | Stabilize MTP graph synchronization |
| 19 | `b7e01ec770a23ce26d96756e98fb023b144cccac` | 2026-10-10 | Stabilize CP MTP and benchmark streaming |
| 20 | `964e053f2c515fb6259bb6a651aaeede3127bd10` | 2026-10-11 | Stabilize CP MTP long-context serving |
| 21 | `7bd5c7c756c707cb1629ae0dcccba9ffa78f928e` | 2026-11-05 | Reserve HiParse transfer hot buffers |
| 22 | `a26d39b93725ada584489141b940f288ba090f93` | 2026-11-17 | Keep MTP ranks on graph path |

---

# 第五部分：代码走读建议

## 1. 推荐讲解顺序

如果听众只有 30 分钟，建议按这个顺序：

1. 先讲 PD disaggregation 的 prefill → Mooncake → decode 流程。
2. 再讲 MTP 的 draft → target verify → draft extend 流程。
3. 然后讲 HiSparse 的 logical/hot/host 三层内存。
4. 最后讲 DP rank divergence 和 CUDA graph admission。

## 2. 最值得带听众看的文件

| 文件 | 看什么 |
| --- | --- |
| `python/sglang/srt/model_executor/pool_configurator.py` | logical/hot 容量计算和 `transfer_reserve_buffers` |
| `python/sglang/srt/managers/hisparse_coordinator.py` | staging、swap-in、verify、finalize 生命周期 |
| `python/sglang/srt/mem_cache/hisparse_spec.py` | speculative tail layout 和约束校验 |
| `python/sglang/srt/disaggregation/mooncake/conn.py` | target/draft 双地址空间与 transfer wait |
| `python/sglang/srt/speculative/eagle_worker_v2.py` | draft/verify 与 graph path 决策 |
| `python/sglang/srt/managers/scheduler_components/dp_attn.py` | DP graph vote 和全局 token metadata |
| `python/sglang/srt/speculative/dp_spec_prefill_coordination.py` | DP rank 的 phase token 计划 |

## 3. 相关测试

| 测试 | 覆盖点 |
| --- | --- |
| `test/registered/unit/server_args/test_cross_machine_cp.py` | 跨机 CP 开关、策略映射、默认拒绝 |
| `test/registered/unit/layers/attention/test_dsa_backend_dp_padding.py` | DP padding 修剪 |
| `test/registered/unit/layers/attention/test_dsa_indexer_idle.py` | idle top-k 占位 |
| `test/registered/unit/spec/test_eagle_pd_dp_fallback.py` | MTP graph/eager rank 一致性 |
| `test/registered/unit/model_executor/test_hisparse_pool_configurator.py` | logical capacity、page padding、transfer reserve |
| `test/registered/unit/disaggregation/test_mooncake_target_only_hisparse.py` | target/draft index 空间和 wire contract |
| `test/registered/unit/spec/test_hisparse_spec_allocation.py` | logical-only speculative extension |
| `test/registered/unit/managers/test_dp_attn_hisparse_mtp_cuda_graph.py` | HiSparse MTP graph vote 和 real request 数 |
| `test/registered/unit/disaggregation/test_mooncake_early_send_wait.py` | early transfer wait event |
| `test/registered/kernels/test_jit_cache.py` | Ninja output escaping |

## 4. 讲解时的一句话总结

> 这个分支的核心创新是把 DSA 长上下文、PD disaggregation、MTP speculative decoding 和 hierarchical sparse KV 组合起来；工程难点在于让所有 rank 对 batch 形状、graph 路径、KV 页、target/draft 地址空间和 transfer 资源保持同一套认知。
