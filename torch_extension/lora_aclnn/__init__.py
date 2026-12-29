# SPDX-License-Identifier: Apache-2.0
"""Ascend 910B LoRA operators for PyTorch."""

from importlib.util import find_spec

import torch

from . import (
    _schemas,  # noqa: F401 -- register schemas before loading C++ kernels
    graph_ops,
)
from .ge_converters import get_lora_ge_backend, register_lora_ge_converters

__all__ = ["get_lora_ge_backend", "graph_ops", "register_lora_ge_converters"]

# A source checkout can run the schema, fake tensor and converter tests on CPU.
# Installed wheels load the dispatcher kernels after the schema definitions.
_extension = find_spec(__name__ + "._C")
if _extension is not None:
    import torch_npu  # noqa: F401

    torch.ops.load_library(_extension.origin)
