# SPDX-License-Identifier: Apache-2.0
"""Deterministic CPU input generation for accuracy and NPU timing runs."""

from dataclasses import dataclass
from itertools import product

import torch

SHRINK = "bgmv_shrink"
EXPAND = "bgmv_expand"
FUSED_A = "lora_shrink_fused"
FUSED_B = "lora_expand_fused"
QUANT = "add_lora_swiglu_quant"
INDEX = "combined_lora_idx_finalize"
ADD_LORA = "add_lora"
BUILD_INDEX = "build_combined_lora_idx"
SINGLE_OPS = (SHRINK, EXPAND, FUSED_A, FUSED_B, QUANT, INDEX)
OPS = (*SINGLE_OPS, ADD_LORA, BUILD_INDEX)
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "i32": torch.int32, "i64": torch.int64}
MUTABLE = {SHRINK: 3, EXPAND: 3, FUSED_B: 6, ADD_LORA: 0}


@dataclass(frozen=True)
class Case:
    op: str
    dtype: str
    tokens: int
    rank: int = 0
    widths: tuple[int, ...] = ()
    slots: int = 4
    offset: int = 0
    tail: int = 0
    scale: float = 0.75
    add: bool = True
    delta: bool = True
    limit: float = 2.0
    top_k: int = 0
    four_d: bool = False
    mixed: bool = True

    @property
    def name(self):
        tag = f"{self.op}-{self.dtype}-t{self.tokens}"
        if self.op in (INDEX, BUILD_INDEX):
            return f"{tag}-k{self.top_k}"
        if self.op == QUANT:
            return f"{tag}-w{self.widths[0]}-delta{int(self.delta)}-clip{self.limit:g}"
        dims = "x".join(map(str, self.widths))
        suffix = f"-offset{self.offset}" if self.op in (EXPAND, ADD_LORA) else ""
        if self.op in (FUSED_B, ADD_LORA):
            suffix += "-add" if self.add else "-overwrite"
        return f"{tag}-r{self.rank}-w{dims}{suffix}"


def accuracy_cases(dtypes, full):
    for dt in dtypes:
        yield Case(SHRINK, dt, 7, 8, (256,))
        yield Case(EXPAND, dt, 7, 8, (97,), offset=3, tail=5)
        yield Case(FUSED_A, dt, 7, 16, (256, 256), four_d=True)
        # More rows than AIVs so a core must write active and inactive rows in succession.
        yield Case(FUSED_A, dt, 128, 8, (16,))
        for add in (True, False):
            yield Case(FUSED_B, dt, 7, 16, (80, 144), tail=16, add=add, four_d=True)
            for offset in (0, 3):
                yield Case(ADD_LORA, dt, 7, 16, (80, 144), offset=offset, tail=16 - offset, add=add, four_d=True)
        yield Case(QUANT, dt, 9, widths=(128,))
        yield Case(QUANT, dt, 9, widths=(64,), delta=False, limit=0.0)
        if not full:
            continue
        for r, k in [(1, 33), (2, 256), (4, 257), (7, 513), (16, 4096), (32, 11776), (64, 11777)]:
            yield Case(SHRINK, dt, 49, r, (k,), scale=-0.5, four_d=True)
        for r in (1, 2, 4, 8, 16, 32, 64):
            yield Case(EXPAND, dt, 17, r, (4097,), offset=3, tail=13, four_d=True)
        for r, t, k, widths in [
            (8, 1, 4096, (512,)),
            (16, 49, 4112, (80, 144, 512, 16)),
            (32, 129, 7168, (4096, 2048)),
            (64, 17, 1024, (128, 256, 128)),
        ]:
            yield Case(FUSED_A, dt, t, r, (k,) * len(widths))
            for add in (True, False):
                yield Case(FUSED_B, dt, t, r, widths, tail=16, add=add)
        for t, width, delta, limit in [
            (1, 64, True, 0.0),
            (1025, 960, False, 3.0),
            (129, 2048, True, 0.0),
            (65, 4096, True, 4.0),
        ]:
            yield Case(QUANT, dt, t, widths=(width,), delta=delta, limit=limit)

    # These ops are integer-only. Run each dtype pair once, independent of projection dtype.
    for dest, expert in product(("i32", "i64"), repeat=2):
        for t in (7, 127, 128, 129) if full else (7,):
            for op in (INDEX, BUILD_INDEX):
                yield Case(op, f"{dest}-{expert}", t, top_k=2)


def benchmark_cases(dtypes, tokens, rank, hidden, slices, slots, quant_width, top_k):
    for t in tokens:
        for dt in dtypes:
            for op in (SHRINK, EXPAND, FUSED_A, FUSED_B):
                count = slices if op in (FUSED_A, FUSED_B) else 1
                yield Case(op, dt, t, rank, (hidden,) * count, slots, mixed=False)
            # Identical matrices and output stride. Only the offset changes dispatch.
            for offset in (0, 3):
                yield Case(ADD_LORA, dt, t, rank, (hidden,) * slices, slots, offset, 16 - offset, mixed=False)
            yield Case(QUANT, dt, t, widths=(quant_width,), mixed=False)
        for op in (INDEX, BUILD_INDEX):
            yield Case(op, "i32-i64", t, slots=slots, top_k=top_k, mixed=False)


def make_inputs(case: Case, seed: int) -> tuple:
    """Create a single case. Its data is independent of the selected subset or run order."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    n, r, op = case.tokens, case.rank, case.op
    slots = torch.arange(n, dtype=torch.int64) % case.slots
    if case.mixed:
        # Include consecutive equal slots, negative and out-of-range IDs.
        pattern = torch.tensor([0, 0, 1, -1, case.slots, case.slots - 1, 2, 1, 1, 1, 1])
        slots = pattern[torch.arange(n) % len(pattern)]
    if op in (INDEX, BUILD_INDEX):
        dest_type, id_type = map(DTYPES.get, case.dtype.split("-"))
        pairs = n * case.top_k
        enabled = torch.ones(case.slots, dtype=torch.int32)
        dest = torch.randperm(pairs, generator=rng)
        experts = torch.arange(pairs) % 8 + 4
        if case.mixed:
            dest[dest >= pairs - max(1, pairs // 7)] = -1
            experts[1::9] = 3
            experts[4::11] = 12
            enabled[1] = 0
            slots = slots[:-1]  # Last token is padding.
        dest, experts = dest.to(dest_type), experts.to(id_type)
        if op == BUILD_INDEX:
            return dest.view(n, -1), experts.view(n, -1), slots, enabled, 4, 8, case.top_k
        inv = torch.argsort(dest.masked_fill(dest < 0, pairs))
        return dest, experts, slots, enabled, inv, 4, 8, case.top_k

    dtype = DTYPES[case.dtype]

    def normal(*shape, std=0.3, target=dtype):
        return (torch.randn(shape, generator=rng) * std).to(target)

    width = case.widths[0]
    if op == QUANT:
        gate = normal(n, 2 * width, std=1.5)
        delta = normal(n, 2 * width) if case.delta else None
        if case.mixed and n > 1:
            gate[0].zero_()
            if delta is not None:
                delta[0].zero_()
        return gate, delta, case.limit

    def weight(w, shrink=False):
        shape = (r, w) if shrink else (w, r)
        stack = normal(case.slots, *shape, std=0.05)
        return stack.unsqueeze(1) if case.four_d else stack

    if op == SHRINK:
        return normal(n, width), weight(width, shrink=True), slots, normal(n, r, target=torch.float32), case.scale
    if op == EXPAND:
        y = normal(n, case.offset + width + case.tail)
        return normal(n, r, target=torch.float32), weight(width), slots, y, case.offset, width
    if op == ADD_LORA:
        y = normal(n, case.offset + sum(case.widths) + case.tail)
        a = [weight(width, shrink=True) for _ in case.widths]
        b = [weight(w) for w in case.widths]
        if case.mixed:
            slots = slots[:-1].int()  # Exercise C++ int64 conversion and padding.
        return y, normal(n, width), a, b, slots, list(case.widths), case.offset, case.scale, case.add, True
    weights = [weight(w, shrink=op == FUSED_A) for w in case.widths]
    s = len(weights)
    weights.extend([weights[0]] * (4 - s))
    if op == FUSED_A:
        return normal(n, width), *weights, slots, s, case.scale
    if op == FUSED_B:
        y = normal(n, sum(case.widths) + case.tail)
        return normal(s, n, r, target=torch.float32), *weights, slots, y, case.add
    raise ValueError(f"Unknown operator {op}")
