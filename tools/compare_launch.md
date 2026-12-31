# 对比 LoRA 直启、ACLNN 和 ADN Python 调用

将 [compare_launch.py](compare_launch.py) 复制到服务器即可运行。脚本使用单张 NPU，无需模型权重或已启动的服务。先加载 CANN 环境和对应算子包，确保各端能导入实际部署的扩展及依赖。请使用同一张空闲卡、相同的 CANN、PyTorch、torch-npu 和队列配置，关闭外部 Profiler 和同步调试。每次测量使用新的输出目录。

| `--backend` | 测量入口 |
| --- | --- |
| `direct` | 旧版 C++ 直启。默认导入 `vllm_ascend.vllm_ascend_C`，调用 `torch.ops._C_ascend` |
| `aclnn` | C++ 经 ACLNN 下发。默认导入已安装的 `lora_aclnn`，调用 `torch.ops.lora_aclnn` |
| `adn` | 服务的 Python 模块。默认导入 `adn_lora_ops`，可用 `--adn-load` 指定模块名或文件 |
| `both` | 默认测 `direct` 和 `aclnn` |
| `all` | 依次测 `direct`、`aclnn` 和 `adn` |

多端运行时，每端使用独立子进程。省略 `--backend` 时，传入 `--adn-load`、`--adn-preload` 或 `--adn-entry` 中的任一项会自动选择 `all`。显式指定的 `--backend` 优先。`--mode both` 单独控制是否同时测 Eager 和 ACL Graph 回放，默认为两者都测。

## 在同一环境运行

若使用默认的两个扩展，先用 `--inspect` 核对实际加载路径和算子签名，再测量。`--inspect` 需要 NPU 环境，只检查入口，不执行精度验证或计时。

```bash
python3 compare_launch.py --inspect
python3 compare_launch.py --device 0 --tokens 1 16 --output ab
```

**三端对比**可让 ACLNN 和 ADN 两端加载同一个 NetOps 库。将下面的模块名、命名空间和路径换成服务器上的实际值。`--direct-load` 和 `--aclnn-load` 接受 Python 模块名或 `.so` 路径，对应的 `--*-ns` 只填 `torch.ops.` 后的名字。`--adn-preload` 在 ADN 子进程导入 Python 文件前加载指定模块或 `.so`，若 Python 模块已经负责注册算子，可省略。

```bash
netops=/path/to/libnetops.so
ops=(
    --direct-load turbo_ops --direct-ns turbo_ops
    --aclnn-load "$netops" --aclnn-ns myops
    --adn-preload "$netops" --adn-load /path/to/adn_lora_ops.py
)
cases=(--device 0 --tokens 1 16 128 --rank 16 --hidden 4096 --dtype bf16)
python3 compare_launch.py "${ops[@]}" --inspect
python3 compare_launch.py --backend all "${ops[@]}" "${cases[@]}" --output abc
```

请确认 C++ 两端都注册了兼容的 `add_lora` 组合入口。若只提供 BGMV 单算子，或暂时只关心 BGMV，可沿用上述 Bash 变量，限定所有后端执行相同用例。

```bash
python3 compare_launch.py "${ops[@]}" "${cases[@]}" --op bgmv_shrink bgmv_expand --output abc_bgmv
```

## 核对 ADN 实际入口

`--adn-load` 可指定文件路径或可导入的模块名。若源码使用包内相对导入，请在服务环境中使用完整模块名，例如 `mypkg.lora.adn_lora_ops`。先单独检查该模块打印的函数名和签名。若默认选择与服务入口不同，可重复使用 `--adn-entry 用例名=函数名`，每个用例最多指定一次。

```bash
python3 compare_launch.py --backend adn --adn-load mypkg.lora.adn_lora_ops --inspect
python3 compare_launch.py --backend adn --adn-load mypkg.lora.adn_lora_ops \
    --adn-entry bgmv_shrink=_k_add_lora_shrink --adn-entry bgmv_expand=_k_add_lora_expand \
    --adn-entry fused=_k_add_lora --inspect
```

默认优先查找 `add_lora_shrink`、`add_lora_expand` 和 `add_lora`，其次查找对应的 `_k_` 前缀函数。前两个用例还支持同名的 BGMV Python 包装函数。核对后，将选定的 `--adn-entry` 参数也传给正式测量命令。脚本只调用实际 Python 函数或方法，不接受直接指向 `torch.ops` 的别名。找不到入口、无法绑定参数或精度校验失败时会报错，不会改用其他后端代测。

## 分环境测量与离线合并

两套 vLLM-Ascend 扩展使用相同模块名时，可在不同环境分别采集。每条命令使用相同的默认测试参数。如需改动形状、用例、模式或计时参数，请对所有后端做相同改动。若 ACLNN 端使用独立的 `lora_aclnn`，去掉第二条命令的 `--aclnn-load` 和 `--aclnn-ns`。

```bash
# 旧版 vLLM-Ascend 环境
python3 compare_launch.py --backend direct --device 0 --output old

# 已迁移的 vLLM-Ascend 环境
python3 compare_launch.py --backend aclnn --device 0 --output new \
    --aclnn-load vllm_ascend.vllm_ascend_C --aclnn-ns _C_ascend

# ADN 服务环境
python3 compare_launch.py --backend adn --device 0 --output python_ops \
    --adn-preload /path/to/libnetops.so --adn-load /path/to/adn_lora_ops.py
```

将 JSON 放到同一台机器上，按 `direct`、`aclnn`、可选的 `adn` 顺序合并。离线合并只需要 Python 标准库，会检查用例是否完整、参数与 NPU 型号是否一致。请核实软件版本和环境差异告警。

```bash
python3 compare_launch.py --compare old/direct.json new/aclnn.json --output merged_ab
python3 compare_launch.py --compare old/direct.json new/aclnn.json python_ops/adn.json --output merged_abc
```

## 每次调用测了什么

| 用例 | 目标计算 | 输入和输出 |
| --- | --- | --- |
| `bgmv_shrink` | 单切片收缩一次 | `[T,H] → [T,R]`，FP32 输出 |
| `bgmv_expand` | 单切片展开一次，偏移为 0 | `[T,R] → [T,W]`，原地累加 |
| `fused` | 一次完整的 `add_lora`，包含融合收缩和融合展开两个核 | `[T,H] → [T,S×W]`，覆盖输出 |

直启和 ACLNN 各调用一次预先绑定的 PyTorch 算子。ADN 调用一次所选 Python 函数，其内部的分支、张量操作和多次下发都会影响测量。BGMV 用例只测一个阶段，不能将它直接与完整的 `fused` 耗时相比。旧版 `add_lora` 使用 14 参数的 decode 路径，关闭 GMM 并启用融合。独立包通过 `use_fused` 启用融合。为了避免旧版回退，`fused` 单切片限 256 tokens，多切片限 1024 tokens。用例不覆盖 Prefill GMM、MoE 通信、服务调度或 `torch.compile`。

默认 `T=1,16`，`H=W=4096`，`R=16`，`S=2`，BF16，4 个槽位，所有 token 选择槽位 0。`--width` 指定每个切片的 W，`--slices` 只影响 `fused`，`--routing round-robin` 轮流选槽。各端使用相同的 CPU 随机种子、连续四维权重和 NPU INT64 索引，计时前分别核对 CPU FP32 参考结果。

## 如何读结果

先看输出目录中的 `comparison.csv`，每行对应一个用例、token 数和模式。`host_ratio` 为 ACLNN 除以直启，`delta_host_us` 为 ACLNN 减直启。三端报告另有 `adn_vs_aclnn_` 和 `adn_vs_direct_` 前缀的比值与差值，分子和被减数都是 ADN。比值大于 1 表示分子一端更慢。`adn_entry` 记录实际调用的 Python 函数。

| 每次调用的指标 | 含义 |
| --- | --- |
| `host_us` | 从发起调用到 Python 重新获得控制权，包括同步执行的 Host 工作、Dispatcher 和可能的队列阻塞。返回后的后台线程工作不在区间内。图模式只测 `replay()` 下发 |
| `device_us` | 独立 [torch-npu Profiler](https://github.com/Ascend/pytorch/blob/master/docs/en/developer_notes/ascend_pytorch_profiler_user_guide.md) 采集的全部计算核时长之和除以调用次数，包含辅助计算，排除等待、同步和单列的 Memcpy |
| `lora_kernel_us` | 可识别的目标 LoRA 核耗时。`fused` 为收缩和展开两核之和 |
| `extra_compute_us` | 目标核以外的计算耗时，例如额外的 Cast 或 Fill。结合 JSON 中的 `kernels` 核对具体算子 |
| `memcpy_us`、`memcpys_per_call` | Profiler 导出中标为 Memcpy 的任务时长和次数。由计算核完成的数据搬运可能计入计算时间 |
| `stream_us` | 单独一轮 NPU Event 的流上间隔，可能包含 Host 下发不及时造成的空闲 |
| `wall_us` | 从第一条下发到该批工作同步完成的总时间除以调用次数。`--iters 1` 时对应单次同步延迟 |

ADN 的 Eager 用例会在计时外再执行一次，使用 `TorchDispatchMode` 记录可见的算子名和调用次数，见 `adn_dispatcher_calls`。`adn_same_bgmv_op=True` 表示其中与 ACLNN 端同名的 BGMV 算子恰好调用了一次，仍可能有其他算子。仅凭同名无法证明加载了相同二进制文件。图回放、非 BGMV 用例或缺少跟踪数据时该列留空。

默认预热 10 次，每轮连续调用 30 次，Host、流间隔与同步完成时间取 9 轮均值的中位数。每轮前清零并同步，expand 在轮内持续累加。初始化和图捕获均在计时外。Profiler 另采 10 次。若要测空队列下的下发耗时，请加 `--iters 1 --repeats 50` 并更换输出目录。用 `--profile-iters 0` 可跳过 Profiler，相关设备统计留空。

优先对照同一 NetOps 库的 ADN 与 ACLNN 结果。若 Eager 的 `host_us` 增长而目标核耗时相近，且 Graph 回放后差距缩小，优先检查 Python 编排、Dispatcher 和下发次数。若 `device_us` 增长，先看 `lora_kernel_us`、`extra_compute_us` 和逐核明细，再检查拷贝。Host 与设备可重叠，不能直接相加。两端差值还会受到调用入口、内部分支和队列状态影响，不能仅凭比值认定是 Python 解释器开销。微测也无法证明实际服务命中了图回放或直接预测首字与增量延迟。

`direct.json`、`aclnn.json` 和可选的 `adn.json` 保留路径、版本、配置、精度误差、每轮样本与逐核明细。`profiles/` 保存原始数据。脚本优先读取 `kernel_details.csv`，缺失时尝试 `op_summary*.csv`。直启与 ACLNN 端核对计算任务总数，若有陌生核名会告警，目标核与额外计算的拆分留空。ADN 端允许辅助计算，但必须识别出预期数量和方向的 LoRA 核。捕获、精度或采集失败时，脚本返回非零退出码并保留已完成项。请检查各端的 `*_error` 字段。缺失值在 CSV 中留空，终端显示 `n/a`。
