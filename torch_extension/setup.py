# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import torch_npu
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension
from torch_npu.utils.cpp_extension import NpuExtension

plugin = Path(torch_npu.__file__).resolve().parent / "include" / "third_party" / "op-plugin"
if not (plugin / "op_plugin/include/npu_cpp_extension.h").is_file():
    raise RuntimeError("Install a torch-npu build with the op-plugin C++ extension headers")

setup(
    name="lora-aclnn",
    version="0.1.0",
    packages=["lora_aclnn"],
    ext_modules=[
        NpuExtension(
            "lora_aclnn._C",
            ["bindings.cpp"],
            include_dirs=[str(plugin)],
            extra_compile_args=["-O2", "-std=c++17"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
