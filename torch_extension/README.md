# 可选 PyTorch 扩展

仅面向昇腾 910B 推理。构建 CANN 算子包时无需安装 PyTorch。本目录通过 torch-npu 提供的 `NpuExtension` 和 `EXEC_NPU_CMD_EXT` 调用八个 ACLNN 接口。

## 安装

先按[根目录说明](../README.md)在 Linux 上构建、安装并激活 `lora_aclnn` 算子包。使用匹配 CANN 的 PyTorch 和 [torch-npu](https://pypi.org/project/torch-npu/2.10.0/) 环境，以下命令从仓库根目录执行。确保在 Python 进程启动前配置好 `ASCEND_CUSTOM_OPP_PATH`，并避免同时加载其他包含同名 CANN 算子的包。

```bash
python -m pip install --no-build-isolation ./torch_extension
python -m pytest -q -rs torch_extension/tests
```

不要在安装后的 NPU 测试中把未编译的 `torch_extension/` 加入 `PYTHONPATH`，否则本地源码可能会遮盖已安装的动态库。

从 0.1.0 或 0.2.0 升级到 0.3.0 时，请先[重新构建并安装 CANN 算子包](../README.md#构建和安装)。确认 `tools/check_package.py` 检查通过，显示 8 个头文件和 16 个 API 符号，然后重装扩展并重启使用扩展的 Python 进程。下面指定系统 GCC，避免 Conda 编译器与系统 `libstdc++` 版本不匹配。

```bash
CC=/usr/bin/gcc CXX=/usr/bin/g++ python -m pip install \
    --no-build-isolation --no-deps --force-reinstall ./torch_extension
```

## 解码示例

```python
import torch
import torch_npu
from lora_aclnn import graph_ops


def decode(x, a, b, slots):
    y = x.new_zeros((x.shape[0], b.shape[-2]))
    graph_ops.add_lora(y, x, [a], [b], slots, [b.shape[-2]], 0, 1.0, False)
    return y


x = torch.ones((3, 32), device="npu", dtype=torch.float16)
a = x.new_ones((2, 8, 32))
b = x.new_ones((2, 64, 8))
slots = torch.tensor([0, 1, -1], device="npu", dtype=torch.long)
with torch.inference_mode():
    y = decode(x, a, b, slots)
    torch.testing.assert_close(y[:, 0].cpu(), torch.tensor([256.0, 256.0, 0.0], dtype=x.dtype))
```

`graph_ops.add_lora` 只调用一次 `torch.ops.lora_aclnn.add_lora`。C++ 在当前 NPU 流上调用 ATen 和已有 ACLNN 接口。融合路径下发一对收缩和展开算子，BGMV 路径逐切片下发收缩和展开。两条路径都原地更新连续的 `y`，返回 `None`。一次 Python 调用可以下发多个设备任务。

每个切片接受形如 `A[L,R,H]` 和 `B[L,W,R]` 的权重，也支持在槽位维后插入一个大小为 1 的轴。完整投影的各切片共用秩和槽位数。槽位索引支持一维 INT32/INT64，过长截断、过短用 `-1` 补齐，负值和越界值表示停用。`add_inputs=False` 时覆盖目标区间并清零其中的停用行，区间外的列不变。

融合路径要求 1 至 4 个切片、秩为 8/16/32/64、偏移为 0 且输入、输出和切片宽度是 16 的倍数。传入 `use_fused=False` 或形状不符合融合条件时走 BGMV，要求秩为 1/2/4/8/16/32/64、小于输入宽度且不超过各切片宽度。这里描述的是省略 `seq_len` 的调用。

## 按序列投影

传入 `seq_len` 时，每个序列提供一个槽位和该段的 token 数。C++ 直接调用 SGMV，优先于融合和 BGMV。以下示例沿用上文的 `x`、`a` 和 `b`。前两行属于序列 0，第三行属于停用序列。两个原生算子均原地更新输出，展开始终累加。

```python
ops = torch.ops.lora_aclnn
seq_slots = torch.tensor([0, -1], device="npu", dtype=torch.long)
seq_len = torch.tensor([2, 1], device="npu", dtype=torch.long)
with torch.inference_mode():
    z = x.new_zeros((3, 8), dtype=torch.float32)
    y_seq = x.new_zeros((3, 64))
    ops.sgmv_shrink(x, a, seq_slots, seq_len, z, 1.0)
    ops.sgmv_expand(z, b, seq_slots, seq_len, y_seq, 0, 64)

    combined = torch.empty_like(y_seq)
    graph_ops.add_lora(combined, x, [a], [b], seq_slots, [64], 0, 1.0, False, seq_len=seq_len)
    torch.testing.assert_close(combined, y_seq)
    torch.testing.assert_close(y_seq[:, 0].cpu(), torch.tensor([256.0, 256.0, 0.0], dtype=x.dtype))
```

- 原生 `sgmv_shrink(x, weight, indices, seq_len, y, scale)` 和 `sgmv_expand(x, weight, indices, seq_len, y, slice_offset, slice_size)` 的两个索引张量须为同设备、等长、连续的一维 INT64 张量。收缩写入 FP32，展开从 FP32 读取并累加到 FP16 或 BF16 输出。两者的秩限制与 BGMV 相同。
- 序列按行连续排列。非正长度跳过，负槽位或越界槽位占用对应行数但保留输出原值。长度和超过行数时截断，未覆盖的尾行保持原值。原生 PyTorch 算子均返回 `None`，需要获取原张量时可用 `graph_ops.sgmv_expand`。
- 下表的投影组合入口可接受 INT32 或 INT64 的槽位和段长，在当前流上转为 INT64。`add_inputs=False` 会先清零整个目标切片，包括停用和未覆盖行。省略 `seq_len` 延续按 token 的行为。本扩展未接入 vLLM 的 Prefill GMM 自动调度。

## C++ 组合接口

以下示例与上面的 `decode` 共用输入。需要在两个阶段之间通信或处理 FP32 中间值时，可以分别调用收缩和展开。

```python
ops = torch.ops.lora_aclnn
with torch.inference_mode():
    z = ops.add_lora_shrink(x, [a], slots, 1.0)
    split_y = torch.empty_like(y)
    ops.add_lora_expand(split_y, z, [b], slots, [64], 0, False)
    torch.testing.assert_close(split_y, y)
```

| `torch.ops.lora_aclnn` 入口 | 语义 |
| --- | --- |
| `add_lora(y, x, a, b, indices, widths, offset, scale, add_inputs, use_fused=True, seq_len=None)` | 一次完成索引规范化、收缩和展开 |
| `add_lora_shrink(x, weights, indices, scale, seq_len=None)` | 逐切片 BGMV 或 SGMV，返回独立的 FP32 矩阵列表，停用行置零 |
| `add_lora_shrink.out(outputs, x, weights, indices, scale, seq_len=None)` | 写入预分配的连续 FP32 矩阵列表，停用行保留原值，兼容 `graph_ops.shrink` |
| `add_lora_expand(y, xs, weights, indices, widths, offset, add_inputs, seq_len=None)` | 把逐切片 FP32 结果展开到 `y`，兼容 `graph_ops.expand` |
| `build_combined_lora_idx(dest, topk_ids, lora_indices, adapter_enabled, first_expert_idx, num_experts, top_k)` | 展平路由对，将负目标排到末尾，排序后调用 `combined_lora_idx_finalize`，返回一维 INT64 索引 |

组合索引要求有效目标位置构成从 0 开始的连续排列，`dest` 和 `topk_ids` 的元素数相同且能被 `top_k` 整除。FP32 排序键支持最多 2²⁴ 个路由对。没有可用的适配器时，返回全为 `-1` 的索引。

## 入图

ACL Graph 使用 `torch.npu.graph` 捕获 C++ 在当前流上下发的任务。重放时原地更新等形状的槽位、路由、掩码和输入。融合、BGMV 和 SGMV 分别捕获。SGMV 可在固定序列数下原地更新段长与槽位。ACL Graph 和 `npugraph_ex` 无需 GE 转换器。

使用 TorchAir GE 编译组合入口时，请把原来的 `torchair.get_npu_backend(...)` 换成下面的 `get_lora_ge_backend(...)`。Dynamo 对每个组合调用保留一个算子节点。该后端在 AOT 处理原地写入之前，把组合调用展开成可跟踪的 ATen 操作与八个底层算子，并自动注册原有转换器。这样连续写入同一 `y` 的 BGMV 或 SGMV 切片会保留依赖关系。分解函数仅在编译时使用。若只调用下表的八个底层算子，可继续使用 `register_lora_ge_converters()` 配合原 TorchAir 后端。参见 [TorchAir 原地算子约定](https://github.com/Ascend/torchair/blob/master/docs/zh/custom_op_graph/in_place_op_cases.md)。

```python
import torchair
from lora_aclnn import get_lora_ge_backend

config = torchair.CompilerConfig()
config.mode = "max-autotune"
backend = get_lora_ge_backend(compiler_config=config)
compiled = torch.compile(decode, backend=backend, fullgraph=True, dynamic=False)
with torch.inference_mode():
    torch.testing.assert_close(compiled(x, a, b, slots), y)
```

| `torch.ops.lora_aclnn` 入口 | Ascend IR | 输出 |
| --- | --- | --- |
| `bgmv_shrink` | BgmvShrink | 原地写入 y |
| `bgmv_expand_` | BgmvExpand | 原地累加到 y 的目标切片 |
| `sgmv_shrink` | SgmvShrink | 按序列写入 FP32 的 y |
| `sgmv_expand` | SgmvExpand | 按序列累加到 y 的目标切片 |
| `lora_shrink_fused` | LoraShrinkFused | FP32 中间张量 |
| `lora_expand_fused` | LoraExpandFused | 原地写入 y |
| `combined_lora_idx_finalize` | CombinedLoraIdxFinalize | INT64 组合索引 |
| `add_lora_swiglu_quant` | AddLoraSwigluQuant | 激活、INT8 量化值、FP32 逐行缩放因子 |

直接调用底层入口时，请使用同一张 NPU 上连续的 ND 张量。组合索引使用 `graph_ops.build_combined_lora_idx` 完成排序和逆排列计算。

## 测试范围

[单卡测试](tests/test_npu.py)检查非默认流、ACL Graph 捕获与重放、全图编译和 GE。图用例在五组输入间切换，覆盖槽位更新、路由变化、停用和恢复适配器。缺少设备或 TorchAir 时相应用例会跳过，请检查 pytest 跳过记录。

仅安装 PyTorch 和 pytest 的环境可从仓库根目录运行以下命令，检查 Meta 全图跟踪、索引补齐和转换器参数。分解测试使用 CPU 模拟底层算子，通过 PyTorch AOT 验证排序、分段投影和输出写入顺序。该测试不执行 NPU 计算或实际 GE 编译。

```bash
PYTHONPATH=./torch_extension python -m pytest -q torch_extension/tests/test_{graph,ge,lowering}.py
```
