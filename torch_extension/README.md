# 可选 PyTorch 扩展

仅面向昇腾 910B 推理。构建 CANN 算子包时无需安装 PyTorch。本目录通过 torch-npu 提供的 `NpuExtension` 和 `EXEC_NPU_CMD_EXT` 调用六个 ACLNN 接口。

## 安装

先按[根目录说明](../README.md)在 Linux 上构建、安装并激活 `lora_aclnn` 算子包。使用匹配 CANN 的 PyTorch 和 [torch-npu](https://pypi.org/project/torch-npu/2.10.0/) 环境，以下命令从仓库根目录执行。确保在 Python 进程启动前配置好 `ASCEND_CUSTOM_OPP_PATH`，并避免同时加载其他包含同名 CANN 算子的包。

```bash
python -m pip install --no-build-isolation ./torch_extension
python -m pytest -q -rs torch_extension/tests
```

不要在安装后的 NPU 测试中把未编译的 `torch_extension/` 加入 `PYTHONPATH`，否则本地源码可能会遮盖已安装的动态库。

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

`graph_ops.add_lora` 原地更新连续的输出矩阵。每个切片接受形如 `A[L,R,H]` 和 `B[L,W,R]` 的权重，也支持在槽位维后插入一个大小为 1 的轴。负槽位表示停用。设置 `add_inputs=False` 时覆盖指定区域并清零其中的停用行。融合路径要求 1 至 4 个切片、秩为 8/16/32/64、偏移为 0 且输入、输出和切片宽度是 16 的倍数。其他可支持的形状走 BGMV。

## 入图

ACL Graph 使用 `torch.npu.graph` 捕获后，重放时原地更新等形状的槽位、路由、掩码和输入。融合与 BGMV 路径分别捕获。TorchAir 的 GE 模式在首次编译前调用注册函数，并遵循 [TorchAir 原地算子约定](https://github.com/Ascend/torchair/blob/master/docs/zh/custom_op_graph/in_place_op_cases.md)。

```python
import torchair
from lora_aclnn import register_lora_ge_converters

if not register_lora_ge_converters():
    raise RuntimeError("TorchAir is unavailable")
config = torchair.CompilerConfig()
config.mode = "max-autotune"
backend = torchair.get_npu_backend(compiler_config=config)
compiled = torch.compile(decode, backend=backend, fullgraph=True, dynamic=False)
with torch.inference_mode():
    torch.testing.assert_close(compiled(x, a, b, slots), y)
```

| `torch.ops.lora_aclnn` 入口 | Ascend IR | 输出 |
| --- | --- | --- |
| `bgmv_shrink` | BgmvShrink | 原地写入 y |
| `bgmv_expand_` | BgmvExpand | 原地累加到 y 的目标切片 |
| `lora_shrink_fused` | LoraShrinkFused | FP32 中间张量 |
| `lora_expand_fused` | LoraExpandFused | 原地写入 y |
| `combined_lora_idx_finalize` | CombinedLoraIdxFinalize | INT64 组合索引 |
| `add_lora_swiglu_quant` | AddLoraSwigluQuant | 激活、INT8 量化值、FP32 逐行缩放因子 |

直接调用底层入口时，请使用同一张 NPU 上连续的 ND 张量。组合索引使用 `graph_ops.build_combined_lora_idx` 完成排序和逆排列计算。

## 测试范围

[单卡测试](tests/test_npu.py)检查非默认流、ACL Graph 捕获与重放、全图编译和 GE。图用例在五组输入间切换，覆盖槽位更新、路由变化、停用和恢复适配器。缺少设备或 TorchAir 时相应用例会跳过，请检查 pytest 跳过记录。

仅安装 PyTorch 和 pytest 的环境可从仓库根目录运行以下命令，检查 Meta 全图跟踪、索引补齐和转换器参数。该测试不执行 NPU 计算。

```bash
PYTHONPATH=./torch_extension python -m pytest -q torch_extension/tests/test_{graph,ge}.py
```
