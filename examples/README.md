# 910B 上的 BgmvShrink 单算子验证

安装本仓库生成的 `.run` 包后，在 Linux 仓库根目录运行下列命令。示例使用设备 0，
直接链接 CANN 和安装包提供的 `libcust_opapi.so`，无需 Python、PyTorch 或 vLLM。
下例沿用[根目录](../README.md)的安装路径。如已安装到其他目录，设置 `LORA_VENDOR` 指向实际的
`vendors/lora_aclnn` 目录。

```bash
source /usr/local/Ascend/cann/set_env.sh
vendor="${LORA_VENDOR:-$PWD/install/vendors/lora_aclnn}"
source "$vendor/bin/set_env.bash"
api="$vendor/op_api"
export LD_LIBRARY_PATH="$api/lib:${LD_LIBRARY_PATH:-}"

mkdir -p build
g++ -std=c++17 examples/bgmv_shrink.cpp -o build/bgmv_shrink \
    -I"$api/include" -I"$api/include/aclnnop" -I"$ASCEND_HOME_PATH/include" \
    -L"$api/lib" -L"$ASCEND_HOME_PATH/lib64" -lcust_opapi -lnnopbase -lacl_rt
./build/bgmv_shrink
```

程序调用 `aclnnBgmvShrinkGetWorkspaceSize` 和 `aclnnBgmvShrink`，同步流后检查全部 32 个 FP32 输出。
输入是 4 行全 1 的 FP16 向量，宽度为 32。两个槽的权重分别全为 1 和 2，秩为 8，缩放因子为 0.5。
对索引 `[1, -1, 0, 2]`，各行期望值分别为 `[32, -7, 16, -7]`。负数和越界索引对应的行应保留初值 `-7`。
成功时打印 `BgmvShrink PASS`，发生错误时返回非零退出码。

编译依赖与两阶段调用流程可参考 [CANN 自定义算子快速入门](https://asc.gitcode.com/guide/programming_guide/advanced_programming/aclnn_operator_development/aclnn_quick_start.html)。
