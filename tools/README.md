# 在 Ascend 910B（A2）上测精度与性能

对比迁移前后的性能，请使用[直启、ACLNN 和 ADN Python 调用对比脚本](compare_launch.md)。默认测直启与 ACLNN 两端，指定 `--adn-load` 可加入服务的 `adn_lora_ops.py`。脚本分别测量 Eager 和 ACL Graph 回放，报告 Host 下发、目标核、额外计算、拷贝、流上间隔及同步完成时间。支持分环境采集和离线合并。

下文的精度与性能脚本调用已安装的 `torch.ops.lora_aclnn` 模块。默认测试八个 ACLNN 单算子，使用 `--op` 可单独测试 C++ 组合入口。使用单张 NPU，无需模型权重或 vLLM。需要 Python 3.10 及以上版本、匹配 CANN 的 PyTorch、torch-npu 及本仓库的 [原生扩展](../torch_extension/README.md)。

## 第一次运行

在 Linux 仓库根目录完成[算子包构建和安装](../README.md#构建和安装)，再执行下列命令。如果运行环境已安装本次构建的扩展，可跳过 `pip install`。

```bash
source /usr/local/Ascend/cann/set_env.sh
export LORA_VENDOR="$PWD/install/vendors/lora_aclnn"
source "$LORA_VENDOR/bin/set_env.bash"
python3 -m pip install --no-build-isolation ./torch_extension
python3 -m tools.accuracy --device 0 --suite smoke --fail-fast
```

`--device` 使用进程可见的逻辑设备号。请勿把未编译的 `torch_extension/` 放入 `PYTHONPATH`，否则可能遮盖已安装的扩展。复测性能时请保持测试卡空闲，关闭同步调试和性能分析器，并保持相同的软件版本、设备及参数。

## 一次运行两组测试

```bash
bash tools/run_a2.sh 0
```

[批量脚本](run_a2.sh) 读取 `LORA_VENDOR`，默认值为 `$PWD/install/vendors/lora_aclnn`。它会加载算子包环境，核对头文件和动态库，运行全量精度及 FP16、BF16 两组性能测试。每次运行创建独立目录 `output/a2-时间-随机后缀/`。

| 文件 | 内容 |
| --- | --- |
| `accuracy.json` | 设备和软件版本、种子、输入参数、每个输出的误差、失败位置及实际值 |
| `benchmark.json` | 数值预检、各轮耗时、延迟统计和吞吐量 |
| `benchmark.csv` | 每个算子、形状、精度和运行模式一行，便于对比 |
| `accuracy.log`、`benchmark.log` | 运行进度与错误信息 |

每个用例结束后更新报告。检查 `results` 数量是否与 `planned` 一致，并检查各项 `passed`。精度出现失败时，批量脚本仍尝试性能测试，性能用例只对通过独立精度预检的参数计时。任一阶段失败时脚本退出码非零。

## 单独测试 SGMV

从旧版升级时，先[重建安装算子包](../README.md#构建和安装)和 [0.3.0 扩展](../torch_extension/README.md#安装)。在已加载 CANN 环境的终端运行下面的命令。

```bash
bash tools/run_a2.sh 0 --sgmv --quick
bash tools/run_a2.sh 0 --sgmv
```

`--sgmv` 只运行 `sgmv_shrink` 和 `sgmv_expand`。全量执行 16 组精度输入，分别测试 Eager、ACL Graph、npugraph_ex 和 TorchAir GE，另有 12 组性能输入分别测 Eager 与 ACL Graph，共 88 项。每次运行生成 `output/sgmv-*/`，包含 `summary.json`、各阶段的 JSON、日志和 `benchmark.csv`。后端选择和误差标准与下面的组合测试相同。

原生算子接收同长度的一维 INT64 槽位和段长。测试包括跨核长序列、零长度和负长度、无效槽位、尾行未覆盖、截断、非零列偏移及非对齐尾块。图精度检查在固定地址上更新段长和槽位。性能用例将 `T` 行均匀分给 `min(T, slots)` 个连续序列。

## 测试 C++ 组合入口

使用已安装的 0.3.0 扩展和对应的八算子包。在仓库根目录运行以下命令，逻辑设备号可替换。

```bash
# 首次快速检查
bash tools/run_a2.sh 0 --composite --quick

# 全量精度、性能和入图精度
bash tools/run_a2.sh 0 --composite
```

脚本调用 [run_composites.py](run_composites.py)，覆盖 `add_lora`、`add_lora_shrink`、`add_lora_shrink.out`、`add_lora_expand` 和 `build_combined_lora_idx`。默认使用 FP16、BF16，整数路由独立测试 INT32/INT64 四种组合。各阶段独立启动 Python 进程。某个阶段失败后，后续阶段仍会运行。

| 阶段 | 全量测试内容 | 报告 |
| --- | --- | --- |
| 精度及 ACL Graph | 46 组输入，分别跑 Eager 和 ACL Graph，共 92 项 | `accuracy.json` |
| 性能 | 39 组输入，分别测 Eager 和 ACL Graph 重放，共 78 项 | `benchmark.json`、`benchmark.csv` |
| npugraph_ex 入图精度 | 46 组静态全图编译，缺少独立包时尝试 TorchAir 的 `reduce-overhead` 后端 | `npugraph_ex.json` |
| TorchAir GE 入图精度 | 46 组，使用 `get_lora_ge_backend` 和 `max-autotune` | `ge.json` |

每次生成独立的 `output/composite-时间-随机后缀/` 目录。先查看 `summary.json` 各阶段的 `passed`、`completed`、`planned` 和 `failures`。若有失败，查看对应的 `.log` 和 JSON 里的 `error`、`checks`、`replays`。缺少所选后端、用例失败或报告不完整都会返回非零退出码。成功的编译用例会记录实际后端和编译次数。

**入图精度**在同一张图上连续测试初始输入、切换激活和路由、全部停用、恢复初始输入。每次都保持原设备地址，恢复需要原地写入的缓冲区。逐轮检查 `eager_vs_cpu`、`graph_vs_cpu`、`graph_vs_eager`。例如 `changed.graph_vs_eager.y0` 表示切换输入后第一个输出切片与 Eager 不符。`torch.compile` 采用 `fullgraph=True, dynamic=False`，每组形状要求恰好编译一次。ACL Graph 的计时只测重放，编译后端仅测精度。

**常用选项**可直接跟在 `--composite` 后。已在当前终端加载算子包环境时，也可以直接调用 Python 脚本。

```bash
# 只测 BF16 完整投影和路由，保留 Eager、ACL Graph 和 GE
python3 -m tools.run_composites --device 0 --dtype bf16 --compile ge \
    --op add_lora build_combined_lora_idx

# 环境未安装编译后端时，仅测 Eager 和 ACL Graph
bash tools/run_a2.sh 0 --composite --compile none

# 单独复现某个编译后端的精度
python3 -m tools.accuracy --device 0 --op add_lora_shrink.out --mode npugraph_ex --suite smoke
python3 -m tools.accuracy --device 0 --op add_lora --mode ge --suite full
```

`--quick` 将精度和入图精度各缩减到 28 组形状，性能只测 16 tokens，预热 3 次、计时 3 轮、每轮 10 次。另可通过 `--compile-suite smoke` 单独缩减编译用例。用 `python3 -m tools.run_composites --list` 预览各阶段命令。自定义性能参数可直接运行以下命令。

```bash
python3 -m tools.accuracy --op add_lora build_combined_lora_idx \
    --suite full --mode both --device 0 --output output/composite-accuracy.json
python3 -m tools.benchmark --op add_lora build_combined_lora_idx \
    --tokens 1 16 128 --rank 16 --hidden 4096 --slices 2 --top-k 8 \
    --dtype both --mode both --device 0 --output output/composite-benchmark.json
```

- `add_lora` 每次调用包括收缩和展开。性能用例名的 `-seqN` 表示 N 个连续序列并使用 SGMV。其余性能用例中 `offset0` 对应融合路径，`offset3` 触发逐切片 BGMV。三条路径使用相同的投影矩阵形状和输出行宽。精度测试还覆盖五切片回退、累加、覆盖、短 INT32 槽位、无效行和切片外列。性能测试采用累加，要求 `--rank` 为 8、16、32 或 64，`--hidden` 是 16 的倍数且大于秩。
- `add_lora_shrink` 为每片分配 FP32 输出，停用行清零。`add_lora_shrink.out` 使用预分配输出，停用行必须保留原值。`add_lora_expand` 验证不等宽切片、非零偏移、覆盖与累加。
- `build_combined_lora_idx` 包括对二维输入展平、屏蔽无效目标、排序和生成索引。若要对照提前准备好逆排列的单算子，可在同一条 `--op` 列表中加入 `combined_lora_idx_finalize`。

## 单独运行精度测试

```bash
python3 -m tools.accuracy --suite full --mode both --device 0
python3 -m tools.accuracy --suite full --op lora_shrink_fused --mode both --device 0
python3 -m tools.accuracy --suite full --op bgmv_expand --dtype bf16 --list
python3 -m tools.accuracy --case bgmv_expand-bf16-t17-r8-w4097-offset3 --mode graph --seed 2026
```

默认单算子 `smoke` 在 eager 模式下执行 24 组输入。`full` 有 108 组，`--mode both` 将每组分别在 eager 和 ACL Graph 下运行，共 216 项。`graph` 用与验证阶段不同的槽位、掩码或激活进行捕获，随后原地更新输入并校验重放输出。跨算子的路由、投影和量化流水线可另用 [test_npu.py](../torch_extension/tests/test_npu.py) 检查。

| 算子 | 重点用例 |
| --- | --- |
| `sgmv_shrink`、`sgmv_expand` | 按序列索引、动态段长、停用行及输出哨兵 |
| `bgmv_shrink` | 小秩及非二次幂秩、11776 和 11777 宽度、负缩放、未激活行 |
| `bgmv_expand` | 秩 1 到 64 的二次幂、非零偏移、4097 列尾块、切片外哨兵 |
| `lora_shrink_fused` | 1 至 4 个切片、连续相同槽位、同一核内有效行紧接停用行、4096、4112 和 7168 输入宽度 |
| `lora_expand_fused` | 不同切片宽度、覆盖与累加、停用行及额外尾列 |
| `add_lora_swiglu_quant` | 有无增量、限幅、全零行、宽度 64 至 4096 |
| `combined_lora_idx_finalize` | INT32/INT64 四种组合、254/256/258 个路由对、非本地专家、无效槽位及短索引 |

[CPU 参考实现](lora_reference.py) 使用相同的已舍入输入，按槽位做 FP32 矩阵乘法，再转换为对应输出类型。浮点逐元素要求 `abs(actual - ref) ≤ atol + rtol × abs(ref)`。非有限值、输出形状或类型不符均判失败。

| 输出 | atol | rtol |
| --- | ---: | ---: |
| FP32 收缩 | 1e-4 | 1e-4 |
| FP16 | 2e-3 | 2e-3 |
| BF16 | 1e-2 | 1e-2 |
| 量化 scale | 1e-7 | 1e-3 |

索引、停用行、切片外区域严格比较。量化以 FP32 激活计算缩放因子，按内核的 FP16 中间舍入方式得到 INT8 参考值。非零行的 INT8 绝对误差至多为 1，且不相等的元素占比不超过 2%。全零行的激活及 scale 必须精确为零，此时任意 INT8 值反量化都为零，因此跳过该行的 INT8 载荷比较。

## 单独运行性能测试

```bash
python3 -m tools.benchmark --device 0 --dtype both --mode both
python3 -m tools.benchmark --op lora_shrink_fused lora_expand_fused \
    --tokens 1 8 32 128 --rank 32 --hidden 7168 --slices 2 --slots 4 \
    --dtype bf16 --warmup 20 --iters 200 --repeats 20 --output output/fused.json
```

- 默认 BF16，批量 `1 16 128`、秩 16、投影每个切片宽度 4096、融合切片数 2、4 个槽位。`--quant-width` 默认 2048，`--top-k` 默认 8。性能输入使用有效槽位轮转，展开采用累加模式。整数索引只测 INT32 目标与 INT64 专家组合一次，不随浮点类型重复。
- 默认预热 10 次，再做 10 轮，每轮 100 次。用 [NPU Event](https://github.com/Ascend/pytorch/blob/v2.10.0/torch_npu/npu/streams.py) 测同一流上算子调用或 [ACL Graph 重放](https://github.com/Ascend/pytorch/blob/v2.10.0/torch_npu/npu/graphs.py) 的间隔，单位为微秒。数据准备、CPU 对照、主机到设备拷贝、图捕获、预热均在计时区间外。
- 对原地累加的展开操作和 `add_lora`，每次运行前在同一流上恢复输出，用逐次事件排除恢复操作。其他算子用一对事件包住一轮。短算子的事件开销及主机下发间隙可能影响结果，若需核函数级耗时可另用分析工具复核。
- 每轮取每次调用的平均时间，`median_us` 和 `p95_us` 分别是各轮均值的中位数和第 95 百分位。CSV 的 `eager_over_graph` 为同组参数的两个中位延迟之比，大于 1 表示图重放更快。
- 吞吐按中位延迟换算。投影及量化以输入行数计 `tokens/s`，两个索引入口均以 `tokens × top_k` 计 `pairs/s`。这些结果只代表所选入口，不能据此推算模型生成速度。

两个脚本均支持 `--list`、`--op`、`--dtype`、`--mode`、`--seed`、`--fail-fast` 和 `--output`，详细选项见 `--help`。指定 `--output` 时请使用新的 JSON 文件名，性能脚本会同时写入同名 CSV。无 NPU 时可用 `python3 -m pytest -q tools/tests` 验证 CPU 参考、比较器、模拟事件和报告逻辑。
