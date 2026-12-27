"""LoRA adapters (`adapters.py`): an adapted reference is the reference of the base model with each adapted matrix
replaced by W + s B A, in the stored layout."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from gguf.constants import GGMLQuantizationType as Q, GGUFValueType as V

from magnitude_references.adapters import Adapter
from magnitude_references.families import open_reference
from magnitude_references.gguf import Package, Value, Writer, quantize

CPU = torch.device("cpu")
TARGETS = ("blk.0.attn_q.weight", "blk.0.attn_v.weight", "blk.1.ffn_down.weight", "output.weight")


def write_adapter(path: Path, base: Package, targets: tuple[str, ...], rank: int, alpha: float, seed: int = 1,
                  architecture: str | None = None, metadata: dict | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """An adapter GGUF in llama.cpp's layout: A [r, in] and B [out, r] (NumPy order) per target, F32."""
    rng = np.random.default_rng(seed)
    pairs = {}
    for target in targets:
        out, cols = base.info(target).array_shape
        pairs[target] = ((rng.standard_normal((rank, cols)) / np.sqrt(cols)).astype(np.float32),
                         (rng.standard_normal((out, rank)) * 0.1).astype(np.float32))
    head = {"general.architecture": Value(V.STRING, architecture or base.architecture),
            "general.type": Value(V.STRING, "adapter"), "adapter.type": Value(V.STRING, "lora"),
            "adapter.lora.alpha": Value(V.FLOAT32, alpha)} | (metadata or {})
    writer = Writer(path, head)
    tensors = [(f"{target}{suffix}", value) for target, pair in pairs.items()
               for suffix, value in zip((".lora_a", ".lora_b"), pair)]
    for name, value in tensors:
        writer.declare(name, tuple(reversed(value.shape)), Q.F32)
    writer.begin()
    for name, value in tensors:
        writer.write(name, quantize(value, Q.F32))
    writer.close()
    return pairs


def write_merged(path: Path, base: Package, pairs: dict, scale: float) -> None:
    """The base GGUF with every adapted matrix replaced by its float32 W + s B A; everything else as stored."""
    writer = Writer(path, base.metadata)
    names = base.names()
    merged = {target: base.tensor(target) + scale * (b @ a) for target, (a, b) in pairs.items()}
    for name in names:
        info = base.info(name)
        writer.declare(name, info.shape, Q.F32 if name in merged else info.type)
    writer.begin()
    for name in names:
        writer.write(name, quantize(merged[name], Q.F32) if name in merged else base.raw(name))
    writer.close()


def test_an_adapted_reference_is_the_merged_model(tiny_llama: Path, tmp_path: Path) -> None:
    base = Package.local(tiny_llama)
    rank, alpha = 4, 8.0
    pairs = write_adapter(tmp_path / "adapter.gguf", base, TARGETS, rank, alpha)
    write_merged(tmp_path / "merged.gguf", base, pairs, alpha / rank)
    tokens = torch.randint(0, 64, (2, 9), generator=torch.Generator().manual_seed(3))
    adapter = Adapter.local(tmp_path / "adapter.gguf", base)
    adapted = open_reference(base, CPU, True, adapter=adapter)
    with torch.no_grad():
        got = adapted.forward(tokens)
        merged = open_reference(tmp_path / "merged.gguf", CPU, True).forward(tokens)
        plain = open_reference(base, CPU, True).forward(tokens)
    assert adapter.unapplied() == []
    torch.testing.assert_close(got, merged, rtol=1e-5, atol=1e-5)
    assert (got - plain).abs().max() > 1e-2  # the adapter moves the logits


def test_alpha_zero_scales_by_one(tiny_llama: Path, tmp_path: Path) -> None:
    base = Package.local(tiny_llama)
    pairs = write_adapter(tmp_path / "adapter.gguf", base, ("blk.0.ffn_up.weight",), 2, 0.0)
    adapter = Adapter.local(tmp_path / "adapter.gguf", base)
    a, b = pairs["blk.0.ffn_up.weight"]
    assert adapter.scale("blk.0.ffn_up.weight") == 1.0
    torch.testing.assert_close(adapter.delta("blk.0.ffn_up.weight", CPU), torch.from_numpy(b @ a))


@pytest.mark.parametrize("case, message", [
    ("architecture", "cannot adapt"),
    ("missing", "no such tensor"),
    ("shape", "does not adapt"),
    ("embedding", "outside the adapter scope"),
    ("kind", "not a LoRA adapter"),
])
def test_an_adapter_that_does_not_fit_its_base_is_refused(tiny_llama: Path, tmp_path: Path, case: str,
                                                          message: str) -> None:
    base = Package.local(tiny_llama)
    path = tmp_path / "adapter.gguf"
    if case == "architecture":
        write_adapter(path, base, ("blk.0.attn_q.weight",), 2, 4.0, architecture="qwen35")
    elif case == "missing":
        write_adapter(path, base, ("blk.0.attn_q.weight",), 2, 4.0)
        renamed = Package.local(path)
        writer = Writer(tmp_path / "renamed.gguf", renamed.metadata)
        names = renamed.names()
        for name in names:
            writer.declare(name.replace("blk.0.", "blk.7."), renamed.info(name).shape, renamed.info(name).type)
        writer.begin()
        for name in names:
            writer.write(name.replace("blk.0.", "blk.7."), renamed.raw(name))
        writer.close()
        path = tmp_path / "renamed.gguf"
    elif case == "shape":
        # A pair for the wrong matrix: attn_k's [16, 32] where attn_q is [32, 32].
        pairs = write_adapter(tmp_path / "k.gguf", base, ("blk.0.attn_k.weight",), 2, 4.0)
        a, b = pairs["blk.0.attn_k.weight"]
        writer = Writer(path, Package.local(tmp_path / "k.gguf").metadata)
        for name, value in (("blk.0.attn_q.weight.lora_a", a), ("blk.0.attn_q.weight.lora_b", b)):
            writer.declare(name, tuple(reversed(value.shape)), Q.F32)
        writer.begin()
        for name, value in (("blk.0.attn_q.weight.lora_a", a), ("blk.0.attn_q.weight.lora_b", b)):
            writer.write(name, quantize(value, Q.F32))
        writer.close()
    elif case == "embedding":
        write_adapter(path, base, ("token_embd.weight",), 2, 4.0)
    else:
        write_adapter(path, base, ("blk.0.attn_q.weight",), 2, 4.0,
                      metadata={"general.type": Value(V.STRING, "model")})
    with pytest.raises(ValueError, match=message):
        Adapter.local(path, base)
