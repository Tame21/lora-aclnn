# SPDX-License-Identifier: Apache-2.0
"""Exercise Dynamo capture and NPU backend selection without an Ascend device."""

import sys
from types import SimpleNamespace

import pytest
import torch
from tools import lora_compile


def test_select_backend(monkeypatch):
    def npu_backend(compiler_config):
        return getattr(compiler_config, "mode", "default")

    def ge_backend(compiler_config):
        return "lora:" + compiler_config.mode

    fake = SimpleNamespace(CompilerConfig=SimpleNamespace, get_npu_backend=npu_backend)
    monkeypatch.setitem(sys.modules, "npugraph_ex", fake)
    monkeypatch.setitem(sys.modules, "torchair", fake)
    monkeypatch.setitem(sys.modules, "lora_aclnn", SimpleNamespace(get_lora_ge_backend=ge_backend))
    assert lora_compile.make_backend("ge") == ("lora:max-autotune", "torchair.max-autotune")
    assert lora_compile.make_backend("npugraph_ex") == ("default", "npugraph_ex")
    monkeypatch.setitem(sys.modules, "npugraph_ex", None)
    assert lora_compile.make_backend("npugraph_ex") == ("reduce-overhead", "torchair.reduce-overhead")
    monkeypatch.setitem(sys.modules, "torchair", None)
    for mode in ("npugraph_ex", "ge"):
        with pytest.raises(ModuleNotFoundError, match="torchair"):
            lora_compile.make_backend(mode)
    with pytest.raises(ValueError, match="Unknown compilation"):
        lora_compile.make_backend("eager")


def test_broken_compiler_is_not_ignored(monkeypatch):
    def broken(name):
        assert name == "npugraph_ex"
        raise ModuleNotFoundError("missing runtime", name="runtime")

    monkeypatch.setattr(lora_compile, "import_module", broken)
    with pytest.raises(ModuleNotFoundError, match="missing runtime"):
        lora_compile.make_backend("npugraph_ex")


@torch.inference_mode()
def test_static_case_compiles_once_and_preserves_mutations(monkeypatch):
    def backend(gm, inputs):
        return gm.forward

    monkeypatch.setattr(lora_compile, "make_backend", lambda mode: (backend, "fake"))

    def project(y, x, slots):
        y.add_(x * slots[:, None])
        return y

    for rows in (2, 3):
        call = lora_compile.compile_call(project, "ge")
        assert call.compilations == 0 and call.backend_name == "fake"
        x = torch.ones((rows, 4))
        y = torch.zeros_like(x)
        ids = torch.ones(rows)
        for slot in (1, 0, 3):
            ids.fill_(slot)
            y.zero_()
            call(y, x, ids)
            torch.testing.assert_close(y, x * slot)
            assert call.compilations == 1
    with pytest.raises(RuntimeError, match="compiled 2"):
        call(y[:1], x[:1], ids[:1])
    torch.compiler.reset()


def test_fails_when_compile_is_disabled(monkeypatch):
    monkeypatch.setattr(lora_compile, "make_backend", lambda mode: (None, "fake"))

    def disabled(fn, *, backend, fullgraph, dynamic):
        assert fullgraph and not dynamic
        return fn

    monkeypatch.setattr(torch, "compile", disabled)
    call = lora_compile.compile_call(torch.neg, "ge")
    with pytest.raises(RuntimeError, match="compiled 0"):
        call(torch.ones(2))
