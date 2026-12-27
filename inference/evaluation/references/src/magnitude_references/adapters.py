"""LoRA adapters in llama.cpp's adapter GGUF, applied to a reference's weights.

The file is the one `convert_lora_to_gguf.py` writes and llama.cpp loads (`llama-adapter.cpp`): metadata
`general.type` "adapter", `adapter.type` "lora" and `adapter.lora.alpha`, and for every adapted base tensor
`<name>` (its GGUF name, `.weight` included) a pair `<name>.lora_a`, `<name>.lora_b`. The converter runs the
base model's own tensor transforms on the pair, so the adapter lives in the base GGUF's stored layout (its row
permutations, v-head order, splits) and is applied there, before the reference undoes those transforms.

In NumPy order a matrix W [out, in] takes A [r, in] and B [out, r]; a stack of expert matrices [E, out, in]
takes one pair per expert, A [E, r, in] and B [E, out, r]. The adapted value is W + s B A with s = alpha / r
(1 when alpha is 0), r being B's last axis, as llama.cpp scales it (`llama_adapter_lora_weight::get_scale`).
A float32 reference adds the product to the decoded weight: the same function as the engine's y = W x + s B (A x),
up to float32 rounding.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from magnitude_references.gguf import Package

SUFFIXES = (".lora_a", ".lora_b")


class Adapter:
    """The LoRA pairs of one adapter GGUF, checked against the base package it adapts."""

    def __init__(self, package: Package, base: Package):
        meta = package.metadata
        kind = meta["general.type"].value if "general.type" in meta else None
        adapter = meta["adapter.type"].value if "adapter.type" in meta else None
        if (kind, adapter) != ("adapter", "lora"):
            raise ValueError(f"not a LoRA adapter GGUF: general.type {kind!r}, adapter.type {adapter!r}")
        if package.architecture != base.architecture:
            raise ValueError(f"adapter for {package.architecture!r} cannot adapt a {base.architecture!r} model")
        self.alpha = float(meta["adapter.lora.alpha"].value) if "adapter.lora.alpha" in meta else 0.0
        self.package = package
        names = package.names()
        stray = [name for name in names if not name.endswith(SUFFIXES)]
        if stray:
            raise ValueError(f"adapter tensors that are not LoRA pairs: {stray[:4]}")
        self.targets = sorted({name.removesuffix(".lora_a").removesuffix(".lora_b") for name in names})
        for target in self.targets:
            self._check(target, base)
        self.applied: set[str] = set()

    @staticmethod
    def local(path: Path, base: Package) -> "Adapter":
        return Adapter(Package.local(Path(path)), base)

    def _check(self, target: str, base: Package) -> None:
        for suffix in SUFFIXES:
            if not self.package.has(target + suffix):
                raise ValueError(f"{target}: the adapter has no {target + suffix}")
        if not base.has(target):
            raise ValueError(f"{target}: the base model has no such tensor")
        if target == "token_embd.weight":
            raise ValueError("token_embd.weight: an embedding adapter is outside the adapter scope")
        weight = base.info(target).array_shape
        a = self.package.info(target + ".lora_a").array_shape
        b = self.package.info(target + ".lora_b").array_shape
        if len(weight) not in (2, 3) or len(a) != len(weight) or len(b) != len(weight):
            raise ValueError(f"{target}: pair {a}, {b} does not match a weight of shape {weight}")
        stack, (out, cols) = weight[:-2], weight[-2:]
        if a[:-2] != stack or b[:-2] != stack or a[-1] != cols or b[-2] != out or a[-2] != b[-1]:
            raise ValueError(f"{target}: pair A {a}, B {b} does not adapt a weight of shape {weight}")

    def scale(self, target: str) -> float:
        rank = self.package.info(target + ".lora_b").array_shape[-1]
        return self.alpha / rank if self.alpha else 1.0

    def delta(self, target: str, device: torch.device, expert: int | None = None) -> torch.Tensor | None:
        """s B A for `target` (one expert's, for a stack), float32 [out, in]; None when the adapter leaves it."""
        if target not in self.targets:
            return None
        self.applied.add(target)
        a, b = (torch.from_numpy(np.ascontiguousarray(self.package.tensor(target + suffix))).to(device)
                for suffix in SUFFIXES)
        if expert is not None:
            a, b = a[expert], b[expert]
        return (b @ a) * self.scale(target)

    def unapplied(self) -> list[str]:
        """Adapted tensors no read has applied: a forward that leaves one is not the adapted model."""
        return sorted(set(self.targets) - self.applied)
