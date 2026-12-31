# LoRA ACLNN for Ascend 910B

面向昇腾 910B 的八个 Ascend C 自定义算子，支持按 token 或按序列的 LoRA 投影、MoE 路由索引及 SwiGLU 逐行量化。使用 CANN 原生工具链生成独立的 `.run` 算子包。构建算子包和运行 [C++ 样例](examples/README.md) 无需安装 vLLM 或 PyTorch。

[可选 PyTorch 扩展](torch_extension/README.md) 提供 C++ 组合入口。`torch.ops.lora_aclnn.add_lora` 支持融合、BGMV 和 [SGMV 投影](torch_extension/README.md#按序列投影)，`build_combined_lora_idx` 在当前 NPU 流上完成排序和路由索引计算。支持分阶段调用、Fake Tensor、ACL Graph 及 TorchAir GE。

**升级至 0.3.0 需要重新构建、安装 CANN 算子包，再重装 PyTorch 扩展**。旧版算子包缺少 `aclnnSgmvShrink` 和 `aclnnSgmvExpand`。建议从只加载了 CANN 环境的新终端开始，避免新旧算子包同时生效。

## 构建和安装

目标环境为 Linux、昇腾 910B、CANN 9.2 开发工具链、CMake 3.19 或以上版本及支持 C++17 的编译器。先按实际安装位置加载 CANN 环境。以下命令在仓库根目录执行。

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh
```

构建脚本在 `build/` 下生成并打印安装包路径。下面将算子安装到项目内的 `install/`，如有多个历史包，请指定本次生成的文件。

```bash
mkdir -p "$PWD/install"
bash build/custom_opp_*.run --install-path="$PWD/install"
export LORA_VENDOR="$PWD/install/vendors/lora_aclnn"
source "$LORA_VENDOR/bin/set_env.bash"
python3 tools/check_package.py "$LORA_VENDOR" --ge
```

每个新终端都需重新加载 CANN 和算子包的环境脚本。请避免在同一进程内加载包含相同算子名的其他包。检查脚本使用 `nm` 核对 8 个头文件、16 个导出符号以及图原型和实现库。要验证实际计算，请运行 [BgmvShrink 单算子示例](examples/README.md)。

### GE 报错找不到 `*_tiling.h` 或 `gmv_*.h`

TorchAir GE 会在已安装的 `op_impl/ai_core/tbe/lora_aclnn_impl/dynamic/` 下重新编译算子。即使二进制执行和 ACL Graph 回放正常，旧版安装包也可能缺少源码旁的私有头文件。`--ge` 会检查这 8 个算子入口的依赖。运行包含 GE 的组合测试时，`tools/run_a2.sh` 会自动触发这项检查。

若当前仓库与已安装的算子包来自同一版本，可用以下命令补齐缺失的私有头文件，并单独复测 GE。脚本先核对全部入口源码和已有头文件，遇到冲突会退出，保留已有文件。源码不同或安装目录不可写时，请按上文将新包安装到独立的可写目录。

```bash
python3 tools/check_package.py "$LORA_VENDOR" --repair-ge-headers "$PWD/ops"
python3 tools/check_package.py "$LORA_VENDOR" --ge
python3 -m tools.accuracy --device 0 --mode ge --suite smoke --dtype both --fail-fast \
    --op add_lora add_lora_shrink add_lora_shrink.out add_lora_expand build_combined_lora_idx
```

### 排查 OpBuild 配置失败

`npu_op_code_gen` 在配置时先将 8 个 `*_def.cpp` 编译成 `build/autogen/libascend_all_ops.so`，再由 CANN 的 `op_build` 加载该库并生成接口。形状推导和 Tiling 源码随图原型库和 Tiling 库编译。

- 出现 `opbuild run failed!` 时，查看 `build/configure.log` 中第一条编译或链接错误。
- 出现 `opbuild ops result: 1` 时，查看同一日志中的 `opbuild ops info`、`dlopen error` 或生成器报错。脚本会追加 `ldd -r` 的依赖检查结果。需要更详细的日志时运行 `ASCEND_GLOBAL_LOG_LEVEL=1 bash build.sh`。

如果日志显示 Conda 编译器生成的库需要系统 `libstdc++.so.6` 缺少的版本（例如 `GLIBCXX_3.4.32`），可保留当前 Python 和 CANN 环境，在仓库根目录执行以下命令。

```bash
bash build.sh --system-gcc
```

该模式要求 `/usr/bin/gcc` 和支持 C++17 的 `/usr/bin/g++`。脚本在构建进程内清除继承的编译和链接选项，用系统编译器生成接口和最终的 Host 库。`build/system-gcc/` 单独保存 CMake 缓存和中间文件，原来的构建目录无需清理。日志仍为 `build/configure.log`，安装包仍在 `build/` 下。后续重编时请继续使用 `--system-gcc`。

## ACLNN 接口

每个算子先调用 `aclnn<名称>GetWorkspaceSize` 获取工作区大小和执行器，再调用 `aclnn<名称>` 在指定流上下发任务。下表按顺序列出第一阶段参数，省略末尾的 `workspaceSize` 和 `executor`。`yRef` 表示原地更新。具体签名以安装目录 `op_api/include` 下的生成头文件为准。

| 接口 | 参数 | 用途 |
| --- | --- | --- |
| [aclnnBgmvShrink](ops/bgmv_shrink) | `x, weight, indices, yRef, scale` | 按槽位收缩，写入 FP32 秩向量 |
| [aclnnBgmvExpand](ops/bgmv_expand) | `x, weight, indices, yRef, sliceOffset, sliceSize` | 展开并累加到目标列 |
| [aclnnSgmvShrink](ops/sgmv_shrink) | `x, weight, indices, seqLen, yRef, scale` | 按序列选取 A 权重，收缩并写入 FP32 结果 |
| [aclnnSgmvExpand](ops/sgmv_expand) | `x, weight, indices, seqLen, yRef, sliceOffset, sliceSize` | 按序列选取 B 权重，展开并累加到目标列 |
| [aclnnLoraShrinkFused](ops/lora_shrink_fused) | `x, wa0, wa1, wa2, wa3, indices, numSlices, scale, z1` | 多切片融合收缩 |
| [aclnnLoraExpandFused](ops/lora_expand_fused) | `z1, wb0, wb1, wb2, wb3, indices, yRef, addInputs` | 多切片融合展开、覆盖或累加 |
| [aclnnAddLoraSwigluQuant](ops/add_lora_swiglu_quant) | `gateUp, deltaOptional, swigluLimit, act, y, scale` | 融合增量、激活和 INT8 量化 |
| [aclnnCombinedLoraIdxFinalize](ops/combined_lora_idx_finalize) | `dest, topkIds, loraIndices, adapterEnabled, inv, firstExpertIdx, numExperts, topK, out` | 根据逆排列生成本地专家与适配器组合索引 |

### 张量约定

- 激活和权重使用 FP16 或 BF16，投影中间值使用 FP32。`T` 为行数，`L` 为槽位数，`R` 为秩。BGMV 和融合投影使用长度为 `T` 的 INT64 索引。负索引或超出槽位范围的索引表示停用。
- **BGMV** 权重形状为 `[L,N,K]` 或 `[L,1,N,K]`。收缩要求 `1 ≤ R ≤ 64` 且 `R < K`。展开支持秩 1、2、4、8、16、32、64，目标切片宽度至少为 `R`。停用行保留原值。
- **SGMV** 使用相同的矩阵形状和秩限制。`indices` 和 `seqLen` 是等长的一维 INT64 张量，每个序列提供一个槽位和该段的 token 数。非正长度跳过，停用槽位仍占用对应行数，超过 `T` 的部分截断。两个原生算子都保留停用行和未覆盖尾行。BGMV 与 SGMV 共用[投影计算代码](ops/gmv)，后者在各核上按段推进，无需展开逐 token 索引。
- **融合投影** 支持 1 到 4 个切片，秩为 8、16、32、64。输入宽度、目标宽度和各切片宽度取 16 的倍数。未使用的权重参数可复用第一个权重。两阶段通过 `z1[S,T,R]` 传递 FP32 结果，`S` 为切片数。展开从第 0 列开始。`addInputs=false` 时覆盖投影区域并清零其中的停用行。
- **SwiGLU 量化** 输入为 `[T,2W]`，`W` 是 64 的倍数且不超过 4096。可选增量与输入同形同类型。输出为原精度激活 `[T,W]`、INT8 量化值 `[T,W]` 及 FP32 缩放因子 `[T]`。
- **MoE 组合索引** 所有输入均为一维。`dest` 和 `topkIds` 各支持 INT32 或 INT64，`adapterEnabled` 为 INT32，其他张量为 INT64。调用方将负目标位置排到末尾，按目标位置排序得到 `inv`。有效行输出 `slot * numExperts + localExpert`，无效行输出 `-1`。

## 图执行与验证

[构建配置](CMakeLists.txt) 同时编译 ACLNN、图原型和 Tiling 库。每个算子目录包含 `op_host` 下的原型、形状和类型推导、分块逻辑，以及 `op_kernel` 下的核函数和 Tiling 结构体。参见 [CANN 算子开发指南](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920/programug/Ascendcopdevg/asc-devkit/docs/zh/guide/programming_guide/advanced_programming/aclnn_operator_development/overview.md)。

在已配置匹配版本的 PyTorch 和 torch-npu 的 910B 主机上，可运行以下命令。组合入口使用 [`get_lora_ge_backend` 接入 TorchAir GE](torch_extension/README.md#入图)。

```bash
python -m pip install --no-build-isolation --no-deps --force-reinstall ./torch_extension
python -m pytest -q -rs torch_extension/tests
```

无 NPU 时可运行 [CPU 图结构测试](torch_extension/README.md#测试范围)。这些测试不执行 Ascend C 核函数。组合入口的实际构建、数值和图重放请在 910B 上验证。

## A2 精度与性能测试

安装算子包和 PyTorch 扩展后，在已加载 CANN 环境的终端执行。下例在逻辑设备 0 上运行。

```bash
python3 -m tools.accuracy --suite smoke --device 0 --fail-fast
bash tools/run_a2.sh 0
bash tools/run_a2.sh 0 --sgmv
bash tools/run_a2.sh 0 --composite
```

`run_a2.sh` 默认测试八个单算子。`--sgmv` 专测这两个新增算子，`--composite` 测试五种 C++ 调用方式。两种专项测试都核对 Eager 精度、ACL Graph 重放精度、`torch.compile` 入图精度，并测量 Eager 和 ACL Graph 性能。可先加 `--quick` 快速检查。结果见各次运行目录下的 `summary.json` 和 `benchmark.csv`。

[A2 测试说明](tools/README.md#测试-c-组合入口) 包含入图后端选择、算子筛选、精度阈值、批量和秩设置及计时方法。

## 来源与许可

基于 vLLM-Ascend 在 `9c74767455c197a03ce91955e624c8ed7702e7a0` 至 `5dd159d7d2acf70c0bfcec1a2055ac52c60a13bf` 期间涉及的 LoRA 内核改编。将原投影内核拆分为两个独立算子，增加了 ACLNN 接口、图注册与独立构建入口。原有版权声明保留在相应源文件中。详见 [Apache License 2.0](LICENSE)。
