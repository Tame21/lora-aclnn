# SPDX-License-Identifier: Apache-2.0
"""Deterministic CPU input generation for accuracy and NPU timing runs."""

from dataclasses import dataclass
from itertools import product

import torch

SHRINK = "bgmv_shrink"
EXPAND = "bgmv_expand"
SGMV_SHRINK = "sgmv_shrink"
SGMV_EXPAND = "sgmv_expand"
SGMV_OPS = (SGMV_SHRINK, SGMV_EXPAND)
FUSED_A = "lora_shrink_fused"
FUSED_B = "lora_expand_fused"
QUANT = "add_lora_swiglu_quant"
INDEX = "combined_lora_idx_finalize"
ADD_LORA = "add_lora"
ADD_SHRINK = "add_lora_shrink"
ADD_SHRINK_OUT = "add_lora_shrink.out"
ADD_EXPAND = "add_lora_expand"
BUILD_INDEX = "build_combined_lora_idx"
SINGLE_OPS = (SHRINK, EXPAND, *SGMV_OPS, FUSED_A, FUSED_B, QUANT, INDEX)
COMPOSITE_OPS = (ADD_LORA, ADD_SHRINK, ADD_SHRINK_OUT, ADD_EXPAND, BUILD_INDEX)
OPS = (*SINGLE_OPS, *COMPOSITE_OPS)
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "i32": torch.int32, "i64": torch.int64}
MUTABLE = {
    SHRINK: 3,
    EXPAND: 3,
    SGMV_SHRINK: 4,
    SGMV_EXPAND: 4,
    FUSED_B: 6,
    ADD_LORA: 0,
    ADD_SHRINK_OUT: 0,
    ADD_EXPAND: 0,
}
SLOT_INPUT = {
    SHRINK: 2,
    EXPAND: 2,
    SGMV_SHRINK: 2,
    SGMV_EXPAND: 2,
    FUSED_A: 5,
    FUSED_B: 5,
    ADD_LORA: 4,
    ADD_SHRINK: 2,
    ADD_SHRINK_OUT: 3,
    ADD_EXPAND: 3,
}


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
    seq_len: tuple[int, ...] = ()

    @property
    def seq_len_input(self):
        # The two native schemas require seq_len, the four composites append it optionally.
        if self.op in SGMV_OPS:
            return 3
        return -1 if self.seq_len else None

    @property
    def name(self):
        tag = f"{self.op}-{self.dtype}-t{self.tokens}"
        if self.op in (INDEX, BUILD_INDEX):
            return f"{tag}-k{self.top_k}"
        if self.op == QUANT:
            return f"{tag}-w{self.widths[0]}-delta{int(self.delta)}-clip{self.limit:g}"
        dims = "x".join(map(str, self.widths))
        suffix = f"-offset{self.offset}" if self.op in (EXPAND, SGMV_EXPAND, ADD_LORA, ADD_EXPAND) else ""
        if self.op in (FUSED_B, ADD_LORA, ADD_EXPAND):
            suffix += "-add" if self.add else "-overwrite"
        if self.seq_len:
            suffix += f"-seq{len(self.seq_len)}"
        return f"{tag}-r{self.rank}-w{dims}{suffix}"


def accuracy_cases(dtypes, full):
    # 12 covered rows out of 17. Empty segments consume no tokens, disabled ones do.
    mixed_lengths = (2, 0, 1, 3, 2, -1, 4)
    for dt in dtypes:
        yield Case(SHRINK, dt, 7, 8, (256,))
        yield Case(EXPAND, dt, 7, 8, (97,), offset=3, tail=5)
        yield Case(SGMV_SHRINK, dt, 17, 8, (257,), scale=-0.5, four_d=True, seq_len=mixed_lengths)
        yield Case(SGMV_EXPAND, dt, 17, 8, (97,), offset=3, tail=5, four_d=True, seq_len=mixed_lengths)
        yield Case(FUSED_A, dt, 7, 16, (256, 256), four_d=True)
        # More rows than AIVs so a core must write active and inactive rows in succession.
        yield Case(FUSED_A, dt, 128, 8, (16,))
        for op in (ADD_SHRINK, ADD_SHRINK_OUT):
            yield Case(op, dt, 7, 16, (256, 256), scale=-0.5, four_d=True)
            yield Case(op, dt, 17, 16, (256, 256), scale=-0.5, four_d=True, seq_len=mixed_lengths)
        yield Case(ADD_EXPAND, dt, 17, 16, (80, 144), offset=3, tail=13, add=False, four_d=True, seq_len=mixed_lengths)
        # Fused-eligible dimensions, but sequence metadata must select SGMV.
        yield Case(ADD_LORA, dt, 17, 16, (80, 144), tail=16, add=False, four_d=True, seq_len=mixed_lengths)
        for add in (True, False):
            yield Case(FUSED_B, dt, 7, 16, (80, 144), tail=16, add=add, four_d=True)
            yield Case(ADD_EXPAND, dt, 7, 16, (80, 144), offset=3, tail=13, add=add, four_d=True)
            for offset in (0, 3):
                yield Case(ADD_LORA, dt, 7, 16, (80, 144), offset=offset, tail=16 - offset, add=add, four_d=True)
        yield Case(QUANT, dt, 9, widths=(128,))
        yield Case(QUANT, dt, 9, widths=(64,), delta=False, limit=0.0)
        if not full:
            continue
        # Single-token truncation, a long sequence spanning cores, and GM/UB tile tails.
        long_lengths = (64, 2, 17, 5, 4, 2, 64)
        for t, rank, k, w, lengths in [
            (1, 1, 33, 65, (3,)),
            (129, 8, 256, 512, long_lengths),
            (73, 64, 11777, 4097, (31, 0, 17, -1, 1, 3, 20)),
        ]:
            yield Case(SGMV_SHRINK, dt, t, rank, (k,), seq_len=lengths)
            yield Case(SGMV_EXPAND, dt, t, rank, (w,), offset=3, tail=13, seq_len=lengths)
        yield Case(ADD_LORA, dt, 129, 8, (128, 64), offset=3, tail=5, seq_len=long_lengths)
        yield Case(ADD_LORA, dt, 49, 32, (4096, 1024), scale=-0.5)
        # Five slices force the packed BGMV workspace even with aligned widths and zero offset.
        yield Case(ADD_LORA, dt, 17, 8, (128, 32, 16, 64, 48), add=False)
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
        # Balanced contiguous sequences. Include each available adapter once when T permits.
        segments = min(t, slots)
        size, extra = divmod(t, segments)
        lengths = tuple(size + (i < extra) for i in range(segments))
        for dt in dtypes:
            for op in SGMV_OPS:
                yield Case(op, dt, t, rank, (hidden,), slots, mixed=False, seq_len=lengths)
            for op in (SHRINK, EXPAND, FUSED_A, FUSED_B, ADD_SHRINK, ADD_SHRINK_OUT, ADD_EXPAND):
                count = 1 if op in (SHRINK, EXPAND) else slices
                yield Case(op, dt, t, rank, (hidden,) * count, slots, mixed=False)
            # Identical matrices and output stride. Only the offset changes dispatch.
            for offset in (0, 3):
                yield Case(ADD_LORA, dt, t, rank, (hidden,) * slices, slots, offset, 16 - offset, mixed=False)
            yield Case(ADD_LORA, dt, t, rank, (hidden,) * slices, slots, tail=16, mixed=False, seq_len=lengths)
            yield Case(QUANT, dt, t, widths=(quant_width,), mixed=False)
        for op in (INDEX, BUILD_INDEX):
            yield Case(op, "i32-i64", t, slots=slots, top_k=top_k, mixed=False)


def make_inputs(case: Case, seed: int) -> tuple:
    """Create a single case. Its data is independent of the selected subset or run order."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    n, r, op = case.tokens, case.rank, case.op
    index_count = len(case.seq_len) if case.seq_len_input is not None else n
    slots = torch.arange(index_count, dtype=torch.int64) % case.slots
    if case.mixed:
        # Include consecutive equal slots, negative and out-of-range IDs.
        pattern = torch.tensor([0, 0, 1, -1, case.slots, case.slots - 1, 2, 1, 1, 1, 1])
        slots = pattern[torch.arange(index_count) % len(pattern)]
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

    metadata = ()
    if case.seq_len_input is not None:
        if op not in SGMV_OPS and case.mixed:
            slots = slots.int()  # The composite bindings normalize INT32 metadata on device.
        metadata = (slots.new_tensor(case.seq_len),)
    if op in (SHRINK, SGMV_SHRINK):
        return (
            normal(n, width),
            weight(width, shrink=True),
            slots,
            *metadata,
            normal(n, r, target=torch.float32),
            case.scale,
        )
    if op in (EXPAND, SGMV_EXPAND):
        y = normal(n, case.offset + width + case.tail)
        return normal(n, r, target=torch.float32), weight(width), slots, *metadata, y, case.offset, width
    if op in (ADD_LORA, ADD_SHRINK, ADD_SHRINK_OUT, ADD_EXPAND) and case.mixed and not metadata:
        slots = slots[:-1].int()  # Exercise C++ int64 conversion and padding.
    if op in (ADD_SHRINK, ADD_SHRINK_OUT):
        args = (normal(n, width), [weight(width, shrink=True) for _ in case.widths], slots, case.scale, *metadata)
        if op == ADD_SHRINK_OUT:
            return [normal(n, r, target=torch.float32) for _ in case.widths], *args
        return args
    if op in (ADD_LORA, ADD_EXPAND):
        y = normal(n, case.offset + sum(case.widths) + case.tail)
        if op == ADD_EXPAND:
            xs = [normal(n, r, target=torch.float32) for _ in case.widths]
            return y, xs, [weight(w) for w in case.widths], slots, list(case.widths), case.offset, case.add, *metadata
        a = [weight(width, shrink=True) for _ in case.widths]
        b = [weight(w) for w in case.widths]
        return y, normal(n, width), a, b, slots, list(case.widths), case.offset, case.scale, case.add, True, *metadata
    weights = [weight(w, shrink=op == FUSED_A) for w in case.widths]
    s = len(weights)
    weights.extend([weights[0]] * (4 - s))
    if op == FUSED_A:
        return normal(n, width), *weights, slots, s, case.scale
    if op == FUSED_B:
        y = normal(n, sum(case.widths) + case.tail)
        return normal(s, n, r, target=torch.float32), *weights, slots, y, case.add
    raise ValueError(f"Unknown operator {op}")
