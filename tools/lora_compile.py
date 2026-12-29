# SPDX-License-Identifier: Apache-2.0
"""Static full-graph compilation for the A2 correctness tests."""

from importlib import import_module

import torch


def make_backend(mode):
    """Return the backend and its actual name for the accuracy report."""
    if mode == "ge":
        import torchair

        from lora_aclnn import get_lora_ge_backend

        config = torchair.CompilerConfig()
        config.mode = "max-autotune"
        return get_lora_ge_backend(compiler_config=config), "torchair.max-autotune"
    if mode != "npugraph_ex":
        raise ValueError(f"Unknown compilation mode {mode!r}")

    try:
        compiler = import_module("npugraph_ex")
    except ModuleNotFoundError as exc:
        if exc.name != "npugraph_ex":
            raise  # An installed compiler with a missing dependency is broken.
        compiler = import_module("torchair")
        config = compiler.CompilerConfig()
        config.mode = "reduce-overhead"
        name = "torchair.reduce-overhead"
    else:
        config = compiler.CompilerConfig()
        name = "npugraph_ex"
    return compiler.get_npu_backend(compiler_config=config), name


def compile_call(fn, mode):
    """Compile one static case and require all its input updates to reuse the graph."""
    # Each case in this test process has its own static shapes and attributes.
    # Clear Dynamo's per-code cache between cases, never between updates.
    torch.compiler.reset()
    backend, name = make_backend(mode)

    def counted_backend(gm, example_inputs):
        graph = backend(gm, example_inputs)
        run.compilations += 1
        return graph

    def run(*args, **kwargs):
        outputs = compiled(*args, **kwargs)
        if run.compilations != 1:
            raise RuntimeError(f"{name}: expected exactly one full graph, compiled {run.compilations}")
        return outputs

    run.compilations = 0
    run.backend_name = name
    compiled = torch.compile(fn, backend=counted_backend, fullgraph=True, dynamic=False)
    return run
