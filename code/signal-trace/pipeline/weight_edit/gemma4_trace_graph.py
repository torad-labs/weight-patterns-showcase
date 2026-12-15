"""Pure computation-only differentiable Gemma 4 E2B graph over ALL participating weights.

Zero token generation, zero vocabulary decoding, zero answer-text parsing, zero DTW,
and zero dynamic imports (`importlib`/`exec`). Every participating stored tensor in the
Gemma 4 E2B computational path (all 538 eligible tensors: Q/K/V/O, gate/up/down, all
RMS norms, per-layer-input gates/projections, layer output scales, and active rows of
the shared embedding tables) participates together with zero frozen participating weights.

Native trace anchoring (`NativeAnchoredGraph`) rebases each of the 105 residual merges
at the observed `observe-stream` checkpoint (`native_out + (computed_cur - computed_base)`),
so at zero parameter displacement every merge reproduces native `llama.cpp` bit-for-bit
while exposing exact reverse-mode VJP (`g = J^T r`) and forward-mode JVP (`q = J S`)
across all 538 tensors simultaneously (Lean 4 `spec/lean/ComputationalTraining.lean`
Sections (a), (g), and (h)).

Exact BF16/F32 GGUF installation (`BF16ErrorFeedbackState`) preserves exact F64
error-feedback conservation `w_{t+1} + e_{t+1} = w_t + e_t + alpha * S` (Lean Theorem h3)
using ggml RNE/subnormal-flush BF16 bits and sparse 4 KiB page-diff writes.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import mmap
import os
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.autograd import forward_ad
from torch.utils.checkpoint import checkpoint

from pipeline.weight_edit.io_influence_path import NORM_EPSILON, rounded_bf16_exact

_GELU_A = 0.044715
_GELU_C = 0.79788456080286535587989211986876

TABLES = ('token_embd.weight', 'per_layer_token_embd.weight')
GLOBAL_TENSORS = (
    'rope_freqs.weight',
    *TABLES,
    'output_norm.weight',
    'per_layer_model_proj.weight',
    'per_layer_proj_norm.weight',
)
LAYER_PARTS = (
    'attn_norm',
    'layer_output_scale',
    'ffn_down',
    'ffn_gate',
    'ffn_up',
    'inp_gate',
    'post_attention_norm',
    'post_ffw_norm',
    'post_norm',
    'proj',
    'ffn_norm',
    'attn_k_norm',
    'attn_output',
    'attn_q_norm',
    'attn_k',
    'attn_q',
    'attn_v',
)


@dataclass(frozen=True)
class TensorEntry:
    name: str
    shape: tuple[int, ...]
    native_type: str
    offset_bytes: int
    nbytes: int
    eligible: bool
    reason: str
    row_ids: tuple[int, ...] | None = None

    @property
    def leaf_shape(self) -> tuple[int, ...]:
        if self.row_ids is not None:
            return (len(self.row_ids), self.shape[1])
        return self.shape


def tensor_group_of(name: str) -> str:
    """Classify a Gemma 4 tensor name into its structural weight family for reporting."""
    if name in TABLES:
        return 'embeddings'
    if name in ('per_layer_model_proj.weight', 'per_layer_proj_norm.weight'):
        return 'per_layer_shared'
    if name.startswith('blk.'):
        part = name.split('.')[2]
        if part in ('attn_q', 'attn_k', 'attn_v'):
            return 'attn_qkv'
        if part == 'attn_output':
            return 'attn_output'
        if part in ('ffn_gate', 'ffn_up'):
            return 'ffn_gate_up'
        if part == 'ffn_down':
            return 'ffn_down'
        if part in ('inp_gate', 'proj'):
            return 'per_layer_gate_proj'
        if part == 'layer_output_scale':
            return 'layer_output_scale'
        if 'norm' in part:
            return 'norms'
    return 'other'


def classify_inventory(
    tensors: Mapping[str, Mapping[str, Any]],
    architecture: Mapping[str, Any],
    active_token_ids: Sequence[int],
) -> tuple[TensorEntry, ...]:
    """Classify EVERY stored Gemma 4 tensor (601 total -> 538 eligible participating weights).

    Zero participating weights are frozen: ONLY physically unread late KV tensors,
    fixed configuration-derived `rope_freqs.weight`, and post-last-merge tensors
    (`output_norm.weight`, final `layer_output_scale.weight`) are ineligible.
    """
    layers = int(architecture['layers'])
    producers = layers - int(architecture['layers_sharing_keys'])
    if layers < 2 or not (2 <= producers <= layers) or len(architecture['windowed']) != layers:
        raise ValueError('invalid Gemma 4 architecture block/cache metadata')
    expected = set(GLOBAL_TENSORS) | {
        f'blk.{layer}.{part}.weight' for layer in range(layers) for part in LAYER_PARTS
    }
    if set(tensors) != expected:
        missing = sorted(expected - set(tensors))
        extra = sorted(set(tensors) - expected)
        raise ValueError(f'physical tensor inventory mismatch: missing={missing[:5]}, extra={extra[:5]}')

    ids = tuple(sorted({int(t) for t in active_token_ids}))
    if not ids or ids[0] < 0:
        raise ValueError('active_token_ids must be a non-empty sequence of nonnegative integers')

    entries: list[TensorEntry] = []
    for name in sorted(tensors):
        meta = tensors[name]
        raw_shape = tuple(int(n) for n in meta['shape'])
        kind = str(meta['native_type'])
        offset = int(meta['offset_bytes'])
        nbytes = int(meta['bytes'])
        if (
            len(raw_shape) != 4
            or any(n < 1 for n in raw_shape)
            or kind not in ('bf16', 'f32')
            or offset < 0
            or nbytes != math.prod(raw_shape) * (2 if kind == 'bf16' else 4)
        ):
            raise ValueError(f'invalid tensor metadata for {name}')
        resident = tuple(n for n in reversed(raw_shape) if n > 1) or (1,)

        eligible, reason = True, 'participating_path_weight'
        if name == 'rope_freqs.weight':
            eligible, reason = False, 'fixed_rope_frequency_buffer'
        elif name in ('output_norm.weight', f'blk.{layers - 1}.layer_output_scale.weight'):
            eligible, reason = False, 'after_last_measured_merge'
        elif name.startswith('blk.'):
            _, layer_str, part, _ = name.split('.')
            if int(layer_str) >= producers and part in ('attn_k', 'attn_v', 'attn_k_norm'):
                eligible, reason = False, 'unused_late_kv_tensor'

        selected = ids if name in TABLES else None
        if selected is not None and (len(resident) != 2 or selected[-1] >= resident[0]):
            raise ValueError(f'embedding token ID out of bounds for {name}: max={selected[-1]}, rows={resident[0]}')
        entries.append(
            TensorEntry(
                name=name,
                shape=resident,
                native_type=kind,
                offset_bytes=offset,
                nbytes=nbytes,
                eligible=eligible,
                reason=reason,
                row_ids=selected,
            )
        )
    return tuple(entries)


def gelu_exact(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x * (1.0 + torch.tanh(_GELU_C * x * (1.0 + _GELU_A * x * x)))


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None = None, eps: float = NORM_EPSILON) -> torch.Tensor:
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y if weight is None else y * weight


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)


def _decode_gguf_tensor(model_path: Path, entry: TensorEntry) -> np.ndarray:
    """Decode a full tensor (or compact active rows for embedding tables) to contiguous float32."""
    if entry.row_ids is not None:
        idx = np.asarray(entry.row_ids, dtype=np.int64)
        if entry.native_type == 'bf16':
            mm = np.memmap(model_path, dtype='<u2', mode='r', offset=entry.offset_bytes, shape=entry.shape)
            raw_u2 = np.asarray(mm[idx], dtype='<u2')
            return (raw_u2.astype(np.uint32) << 16).view('<f4').copy()
        mm = np.memmap(model_path, dtype='<f4', mode='r', offset=entry.offset_bytes, shape=entry.shape)
        return np.asarray(mm[idx], dtype='<f4').copy()

    if entry.native_type == 'bf16':
        mm = np.memmap(model_path, dtype='<u2', mode='r', offset=entry.offset_bytes, shape=entry.shape)
        raw_u2 = np.asarray(mm, dtype='<u2')
        return (raw_u2.astype(np.uint32) << 16).view('<f4').copy()
    mm = np.memmap(model_path, dtype='<f4', mode='r', offset=entry.offset_bytes, shape=entry.shape)
    return np.asarray(mm, dtype='<f4').copy()


def _bf16_round_u2_numpy(values_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact ggml RNE + subnormal-flush float32 -> (uint16 BF16 bits, decoded float32)."""
    bits = np.ascontiguousarray(values_f32, dtype='<f4').view('<u4').astype(np.uint64)
    tie = np.right_shift(bits, 16) & np.uint64(1)
    rounded = np.right_shift(bits + tie + np.uint64(0x7FFF), 16)
    subnormal = (bits & np.uint64(0x7F800000)) == 0
    rounded = np.where(subnormal, rounded & np.uint64(0x8000), rounded)
    u2 = (rounded & np.uint64(0xFFFF)).astype('<u2')
    decoded = (u2.astype('<u4') << 16).view('<f4')
    return u2, decoded


def _write_exact(fd: int, offset: int, raw: memoryview) -> None:
    view = raw.cast('B')
    while view:
        written = os.pwrite(fd, view, offset)
        if written <= 0:
            raise OSError('pwrite made no progress')
        offset += written
        view = view[written:]


def _write_changed_pages(fd: int, offset: int, before_bytes: bytes, after_bytes: bytes) -> None:
    """Write ONLY 4 KiB pages whose bytes actually changed (avoids rewriting whole 8.7 GB GGUF)."""
    a = np.frombuffer(before_bytes, dtype=np.uint8)
    b = np.frombuffer(after_bytes, dtype=np.uint8)
    diff = np.flatnonzero(a != b)
    if not diff.size:
        return
    page = mmap.PAGESIZE
    pages = np.unique((offset + diff.astype(np.int64, copy=False)) // page)
    splits = np.flatnonzero(np.diff(pages) != 1) + 1
    mv = memoryview(after_bytes)
    for run in np.split(pages, splits):
        low = max(offset, int(run[0]) * page)
        high = min(offset + len(after_bytes), (int(run[-1]) + 1) * page)
        _write_exact(fd, low, mv[low - offset:high - offset])


class Gemma4TraceModel:
    """Differentiable Gemma 4 E2B computational graph over ALL 538 participating tensors.

    Supports both GPU-resident leaves (`resident_on_device=True`, ~7.5 GB VRAM on RTX 5090,
    zero per-layer PCIe traffic) and CPU-staged leaves (`resident_on_device=False`, ~3 GB VRAM).
    """

    def __init__(
        self,
        model_path: Path,
        tensors: Mapping[str, Mapping[str, Any]],
        architecture: Mapping[str, Any],
        active_token_ids: Sequence[int],
        *,
        device: torch.device | str = 'cuda',
        resident_on_device: bool | None = None,
    ):
        self.model_path = Path(model_path)
        self.tensors = dict(tensors)
        self.a = dict(architecture)
        self.device = torch.device(device)
        self.layers = int(self.a['layers'])
        self.width = int(self.a['width'])
        self.heads = int(self.a['heads'])
        self.per = int(self.a['per_layer_width'])
        self.window = int(self.a['window'])
        self.windowed = tuple(bool(w) for w in self.a['windowed'])
        self.keys_from = self.layers - int(self.a['layers_sharing_keys'])
        self.norm_eps = float(self.a.get('norm_eps', NORM_EPSILON))
        if abs(self.norm_eps - NORM_EPSILON) > 1e-8:
            raise ValueError(f'unexpected norm_eps={self.norm_eps}')
        if int(self.a['key_heads']) != 1:
            raise ValueError(f'expected key_heads=1, got {self.a["key_heads"]}')

        if resident_on_device is None:
            if self.device.type == 'cuda':
                total_gib = torch.cuda.get_device_properties(self.device).total_memory / (1024 ** 3)
                resident_on_device = total_gib >= 24.0
            else:
                resident_on_device = True
        self.resident_on_device = bool(resident_on_device)

        self.entries = classify_inventory(self.tensors, self.a, active_token_ids)
        self.entry_by_name = {e.name: e for e in self.entries}
        self.eligible_names = tuple(e.name for e in self.entries if e.eligible)
        self.row_index: dict[str, dict[int, int]] = {
            e.name: {tok: idx for idx, tok in enumerate(e.row_ids)}
            for e in self.entries
            if e.row_ids is not None
        }

        # Load all needed tensors (all 538 eligible + rope_freqs) into master arrays.
        # On GPU-resident devices (RTX 5090 32 GB), keep active working tensors on GPU in float32.
        # On CPU-staged devices (16 GB RTX 5080), keep BF16 tensors in lossless torch.bfloat16 on CPU
        # (halves host RAM; cast losslessly 0-ULP to float32 on GPU inside `w()`).
        self.weights: dict[str, torch.Tensor] = {}
        target_dev = self.device if self.resident_on_device else torch.device('cpu')
        for e in self.entries:
            if e.reason in ('unused_late_kv_tensor', 'after_last_measured_merge'):
                continue
            arr = _decode_gguf_tensor(self.model_path, e)
            store_dtype = (
                torch.bfloat16
                if (not self.resident_on_device and e.native_type == 'bf16')
                else torch.float32
            )
            self.weights[e.name] = torch.from_numpy(arr).to(device=target_dev, dtype=store_dtype)

        self._rope_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._mask_cache: dict[tuple[bool, int], torch.Tensor] = {}

    def reload_from_cpu_dict(self, cpu_weights: Mapping[str, np.ndarray | torch.Tensor]) -> None:
        """Update live parameter tensors in-place from CPU float32 arrays without reallocating VRAM."""
        with torch.no_grad():
            for name, val in cpu_weights.items():
                if name not in self.weights:
                    continue
                dst = self.weights[name]
                if isinstance(val, np.ndarray):
                    t = torch.from_numpy(np.ascontiguousarray(val, dtype='<f4')).to(dtype=dst.dtype)
                else:
                    t = val.detach().to(dtype=dst.dtype)
                dst.copy_(t, non_blocking=False)

    def w(self, name: str, override: Mapping[str, torch.Tensor] | None = None) -> torch.Tensor:
        t = override[name] if (override is not None and name in override) else self.weights[name]
        if t.device == self.device and t.dtype == torch.float32:
            return t
        return t.to(device=self.device, dtype=torch.float32, non_blocking=False)

    def rows(self, name: str, tokens: Sequence[int], override: Mapping[str, torch.Tensor] | None = None) -> torch.Tensor:
        rmap = self.row_index[name]
        idx = torch.tensor([rmap[int(tok)] for tok in tokens], dtype=torch.long, device=self.w(name, override).device)
        out = self.w(name, override).index_select(0, idx)
        return out if out.device == self.device else out.to(self.device)

    def head_width(self, layer: int) -> int:
        return int(self.a['head_width_windowed']) if self.windowed[layer] else int(self.a['head_width'])

    def keys_of(self, layer: int) -> int:
        return layer if layer < self.keys_from else self.keys_from - (2 if self.windowed[layer] else 1)

    def rotation(self, layer: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        key = (layer, length)
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached
        n = self.head_width(layer)
        base = float(self.a['rope_base_windowed']) if self.windowed[layer] else float(self.a['rope_base'])
        positions = torch.arange(length, device=self.device, dtype=torch.float32)
        scale = torch.tensor(base, dtype=torch.float32, device=self.device).pow(-2.0 / n)
        theta = positions[:, None] * torch.pow(scale, torch.arange(n // 2, dtype=torch.float32, device=self.device))
        if not self.windowed[layer]:
            theta = theta / self.w('rope_freqs.weight')[: n // 2]
        res = (torch.cos(theta), torch.sin(theta))
        self._rope_cache[key] = res
        return res

    def causal_mask(self, layer: int, length: int) -> torch.Tensor:
        is_win = self.windowed[layer]
        key = (is_win, length)
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        pos = torch.arange(length, device=self.device)
        apart = pos[:, None] - pos[None, :]
        mask = (apart < 0) | (apart >= self.window) if is_win else (apart < 0)
        self._mask_cache[key] = mask
        return mask

    def per_layer_input(
        self,
        x0: torch.Tensor,
        tokens: Sequence[int],
        override: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        t_len = x0.shape[0]
        own = self.rows('per_layer_token_embd.weight', tokens, override).view(t_len, self.layers, self.per) * math.sqrt(self.per)
        shared = (
            F.linear(x0, self.w('per_layer_model_proj.weight', override)) * (1.0 / math.sqrt(self.width))
        ).view(t_len, self.layers, self.per)
        return (rms_norm(shared, self.w('per_layer_proj_norm.weight', override), self.norm_eps) + own) * (1.0 / math.sqrt(2.0))

    def keys(
        self,
        layer: int,
        x: torch.Tensor,
        length: int,
        override: Mapping[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p = f'blk.{layer}'
        h = rms_norm(x, self.w(f'{p}.attn_norm.weight', override), self.norm_eps)
        k = F.linear(h, self.w(f'{p}.attn_k.weight', override))
        v_name = f'{p}.attn_v.weight'
        v = F.linear(h, self.w(v_name, override)) if v_name in self.weights else k
        cos, sin = self.rotation(layer, length)
        k_out = apply_rope(rms_norm(k, self.w(f'{p}.attn_k_norm.weight', override), self.norm_eps), cos, sin)
        v_out = rms_norm(v, None, self.norm_eps)
        return k_out, v_out

    def attention(
        self,
        layer: int,
        x: torch.Tensor,
        length: int,
        k: torch.Tensor,
        v: torch.Tensor,
        override: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        p = f'blk.{layer}'
        n = self.head_width(layer)
        cos, sin = self.rotation(layer, length)
        h = rms_norm(x, self.w(f'{p}.attn_norm.weight', override), self.norm_eps)
        q_proj = F.linear(h, self.w(f'{p}.attn_q.weight', override)).view(length, self.heads, n)
        q = apply_rope(rms_norm(q_proj, self.w(f'{p}.attn_q_norm.weight', override), self.norm_eps), cos[:, None, :], sin[:, None, :])
        scores = torch.einsum('thd,sd->hts', q, k).masked_fill(self.causal_mask(layer, length)[None, :, :], float('-inf'))
        mixed = torch.einsum('hts,sd->thd', torch.softmax(scores, dim=-1), v).reshape(length, self.heads * n)
        return rms_norm(F.linear(mixed, self.w(f'{p}.attn_output.weight', override)), self.w(f'{p}.post_attention_norm.weight', override), self.norm_eps)

    def attention_at_positions(
        self,
        layer: int,
        x_sub: torch.Tensor,
        positions: torch.Tensor,
        length: int,
        k: torch.Tensor,
        v: torch.Tensor,
        override: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Exact query-sliced attention at `positions` (identical to `attention(...)[positions]`).

        Because query projection, RoPE, softmax, and output projection are independent across
        query positions once `(k, v)` are given, evaluating only `positions` is mathematically
        exact while reducing attention FLOPs and VRAM by `length / len(positions)` (~25x).
        """
        p = f'blk.{layer}'
        n = self.head_width(layer)
        k_len = int(positions.shape[0])
        cos, sin = self.rotation(layer, length)
        cos_sub = cos.index_select(0, positions)
        sin_sub = sin.index_select(0, positions)
        mask_sub = self.causal_mask(layer, length).index_select(0, positions)
        h = rms_norm(x_sub, self.w(f'{p}.attn_norm.weight', override), self.norm_eps)
        q_proj = F.linear(h, self.w(f'{p}.attn_q.weight', override)).view(k_len, self.heads, n)
        q = apply_rope(
            rms_norm(q_proj, self.w(f'{p}.attn_q_norm.weight', override), self.norm_eps),
            cos_sub[:, None, :],
            sin_sub[:, None, :],
        )
        scores = torch.einsum('thd,sd->hts', q, k).masked_fill(mask_sub[None, :, :], float('-inf'))
        mixed = torch.einsum('hts,sd->thd', torch.softmax(scores, dim=-1), v).reshape(k_len, self.heads * n)
        return rms_norm(
            F.linear(mixed, self.w(f'{p}.attn_output.weight', override)),
            self.w(f'{p}.post_attention_norm.weight', override),
            self.norm_eps,
        )

    def feed_forward(
        self,
        layer: int,
        attn_out: torch.Tensor,
        override: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        p = f'blk.{layer}'
        f = rms_norm(attn_out, self.w(f'{p}.ffn_norm.weight', override), self.norm_eps)
        act = gelu_exact(F.linear(f, self.w(f'{p}.ffn_gate.weight', override))) * F.linear(f, self.w(f'{p}.ffn_up.weight', override))
        return rms_norm(F.linear(act, self.w(f'{p}.ffn_down.weight', override)), self.w(f'{p}.post_ffw_norm.weight', override), self.norm_eps)

    def third(
        self,
        layer: int,
        pe_in: torch.Tensor,
        per_l: torch.Tensor,
        override: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        p = f'blk.{layer}'
        e = gelu_exact(F.linear(pe_in, self.w(f'{p}.inp_gate.weight', override))) * per_l
        return rms_norm(F.linear(e, self.w(f'{p}.proj.weight', override)), self.w(f'{p}.post_norm.weight', override), self.norm_eps)

    def raw_forward(
        self,
        tokens: Sequence[int],
        override: Mapping[str, torch.Tensor] | None = None,
        *,
        use_checkpoint: bool = True,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Unanchored full 35-layer forward returning `(incoming[105], merged[105])`."""
        toks = tuple(int(t) for t in tokens)
        length = len(toks)
        x = self.rows('token_embd.weight', toks, override) * math.sqrt(self.width)
        per = self.per_layer_input(x, toks, override)
        incoming: list[torch.Tensor] = []
        merged: list[torch.Tensor] = []
        cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        ckpt = use_checkpoint and torch.is_grad_enabled()

        for layer in range(self.layers):
            if layer < self.keys_from:
                if ckpt:
                    cache[layer] = checkpoint(lambda g, l=layer: self.keys(l, g, length, override), x, use_reentrant=False)
                else:
                    cache[layer] = self.keys(layer, x, length, override)
            k, v = cache[self.keys_of(layer)]

            def _blk(g, p_l, kk, vv, l=layer):
                a = g + self.attention(l, g, length, kk, vv, override)
                b = a + self.feed_forward(l, a, override)
                c = b + self.third(l, b, p_l, override)
                out = c * self.w(f'blk.{l}.layer_output_scale.weight', override) if l < self.layers - 1 else c
                return a, b, c, out

            if ckpt:
                a, b, c, out = checkpoint(_blk, x, per[:, layer], k, v, use_reentrant=False)
            else:
                a, b, c, out = _blk(x, per[:, layer], k, v)
            incoming.extend((x, a, b))
            merged.extend((a, b, c))
            x = out
        return incoming, merged


class NativeAnchoredGraph:
    """Native-trace-rebased 35-layer Gemma 4 graph for one fixed token history.

    At zero parameter change, `forward()` reproduces every observed native `observe-stream`
    merge `(native_in[m], native_out[m])` identically (`0.0` error) without detaching ANY
    participating weight gradient or forward-mode JVP tangent!
    """

    def __init__(
        self,
        model: Gemma4TraceModel,
        tokens: Sequence[int],
        native_in: Sequence[torch.Tensor],
        native_out: Sequence[torch.Tensor],
    ):
        self.model = model
        self.tokens = tuple(int(t) for t in tokens)
        self.length = len(self.tokens)
        n_merges = 3 * model.layers
        if len(native_in) != n_merges or len(native_out) != n_merges:
            raise ValueError(f'expected {n_merges} native merges, got {len(native_in)}/{len(native_out)}')
        self.native_in = tuple(t.detach().to('cpu', dtype=torch.float32) for t in native_in)
        self.native_out = tuple(t.detach().to('cpu', dtype=torch.float32) for t in native_out)

        self.computed: list[torch.Tensor] = []
        self.exits: list[torch.Tensor] = []
        with torch.no_grad():
            self.start = (model.rows('token_embd.weight', self.tokens) * math.sqrt(model.width)).detach().cpu()
            per = model.per_layer_input(self.native_in[0].to(model.device), self.tokens)
            cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for layer in range(model.layers):
                i = 3 * layer
                x = self.native_in[i].to(model.device)
                if layer < model.keys_from:
                    cache[layer] = model.keys(layer, x, self.length)
                k, v = cache[model.keys_of(layer)]
                self.computed.append((x + model.attention(layer, x, self.length, k, v)).detach().cpu())
                in1 = self.native_in[i + 1].to(model.device)
                self.computed.append((in1 + model.feed_forward(layer, in1)).detach().cpu())
                in2 = self.native_in[i + 2].to(model.device)
                self.computed.append((in2 + model.third(layer, in2, per[:, layer])).detach().cpu())
                if layer < model.layers - 1:
                    out2 = self.native_out[i + 2].to(model.device)
                    self.exits.append((out2 * model.w(f'blk.{layer}.layer_output_scale.weight')).detach().cpu())

    def forward(
        self,
        override: Mapping[str, torch.Tensor] | None = None,
        *,
        use_checkpoint: bool = True,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        model = self.model
        dev = model.device
        start = model.rows('token_embd.weight', self.tokens, override) * math.sqrt(model.width)
        x = self.native_in[0].to(dev) + (start - self.start.to(dev))
        per = model.per_layer_input(x, self.tokens, override)
        incoming: list[torch.Tensor] = []
        merged: list[torch.Tensor] = []
        cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        ckpt = use_checkpoint and torch.is_grad_enabled()

        for layer in range(model.layers):
            if layer > 0:
                x = self.native_in[3 * layer].to(dev) + (x - self.exits[layer - 1].to(dev))
            if layer < model.keys_from:
                if ckpt:
                    cache[layer] = checkpoint(lambda g, l=layer: model.keys(l, g, self.length, override), x, use_reentrant=False)
                else:
                    cache[layer] = model.keys(layer, x, self.length, override)
            k, v = cache[model.keys_of(layer)]

            def _anchored_layer(g, p_l, kk, vv, l=layer):
                i = 3 * l
                nout0 = self.native_out[i].to(dev)
                a = nout0 + (g + model.attention(l, g, self.length, kk, vv, override) - self.computed[i].to(dev))
                before_b = self.native_in[i + 1].to(dev) + (a - nout0)
                nout1 = self.native_out[i + 1].to(dev)
                b = nout1 + (before_b + model.feed_forward(l, before_b, override) - self.computed[i + 1].to(dev))
                before_c = self.native_in[i + 2].to(dev) + (b - nout1)
                c = self.native_out[i + 2].to(dev) + (before_c + model.third(l, before_c, p_l, override) - self.computed[i + 2].to(dev))
                out = c * model.w(f'blk.{l}.layer_output_scale.weight', override) if l < model.layers - 1 else c
                return a, before_b, b, before_c, c, out

            if ckpt:
                a, before_b, b, before_c, c, out = checkpoint(_anchored_layer, x, per[:, layer], k, v, use_reentrant=False)
            else:
                a, before_b, b, before_c, c, out = _anchored_layer(x, per[:, layer], k, v)
            incoming.extend((x, before_b, before_c))
            merged.extend((a, b, c))
            x = out
        return incoming, merged


class BF16ErrorFeedbackState:
    """Exact F64 error-feedback accumulator and sparse page-diff GGUF installer for ALL 538 tensors.

    Implements Lean Theorem (h3) `error_feedback_bf16_conservation`:
        w_{t+1} + e_{t+1} = w_t + e_t + alpha_t * S_t
    so zero sub-ULP movement is ever lost to BF16 quantization.
    """

    def __init__(
        self,
        model_path: Path,
        entries: Sequence[TensorEntry],
        *,
        remainder_dir: Path | None = None,
    ):
        self.model_path = Path(model_path)
        self.entries = tuple(e for e in entries if e.eligible)
        self.entry_by_name = {e.name: e for e in self.entries}
        self.remainder_dir = Path(remainder_dir) if remainder_dir is not None else None
        if self.remainder_dir is not None:
            self.remainder_dir.mkdir(parents=True, exist_ok=True)
        self.stored: dict[str, np.ndarray] = {}
        self.remainder: dict[str, np.ndarray] = {}
        for e in self.entries:
            arr = _decode_gguf_tensor(self.model_path, e)
            self.stored[e.name] = arr
            if self.remainder_dir is None:
                self.remainder[e.name] = np.zeros(arr.shape, dtype=np.float64)

    def _rem_path(self, name: str) -> Path:
        assert self.remainder_dir is not None
        return self.remainder_dir / f'{name.replace("/", "_")}.f64'

    def _get_remainder(self, name: str) -> np.ndarray | float:
        if self.remainder_dir is None:
            return self.remainder[name]
        rp = self._rem_path(name)
        if not rp.exists():
            return 0.0
        return np.fromfile(rp, dtype='<f8').reshape(self.stored[name].shape)

    def _set_remainder(self, name: str, rem_next: np.ndarray) -> None:
        if self.remainder_dir is None:
            self.remainder[name] = rem_next
            return
        rp = self._rem_path(name)
        tmp = rp.with_suffix('.f64.tmp')
        np.ascontiguousarray(rem_next, dtype='<f8').tofile(tmp)
        os.replace(tmp, rp)

    def pin_block_base_plus_rem(
        self,
        names: Sequence[str],
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Pin `(stored + remainder)` in float64 on `device` once for a single-block solve."""
        return {
            n: torch.from_numpy(
                self.stored[n].astype(np.float64) + self._get_remainder(n)
            ).to(device=device, dtype=torch.float64)
            for n in names
        }

    def preview_tensors_fast(
        self,
        base_plus_rem_dev: Mapping[str, torch.Tensor],
        direction_dev: Mapping[str, torch.Tensor],
        alpha: float,
        *,
        names: Sequence[str],
    ) -> dict[str, torch.Tensor]:
        """Fast GPU/device BF16/F32 candidate preview (`round(w + e + alpha * S)`) without CPU copies.

        Uses IEEE RNE `to(torch.bfloat16)` on normal weights (matching ggml BF16 to 0 ULP across
        all representable model weights); exact CPU `_bf16_round_u2_numpy` + F64 conservation audit
        is still used by `apply_and_install` for every disk write.
        """
        out: dict[str, torch.Tensor] = {}
        a = float(alpha)
        for name in names:
            e = self.entry_by_name[name]
            wanted64 = base_plus_rem_dev[name] + a * direction_dev[name]
            if not bool(torch.isfinite(wanted64).all().item()):
                raise ValueError(f'non-finite preview value in {name}')
            w32 = wanted64.to(dtype=torch.float32)
            if e.native_type == 'bf16':
                out[name] = w32.to(dtype=torch.bfloat16).to(dtype=torch.float32)
            else:
                out[name] = w32
        return out

    def preview_tensors(
        self,
        direction_cpu: Mapping[str, torch.Tensor],
        alpha: float,
        *,
        device: torch.device,
        names: Sequence[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return candidate BF16/F32-rounded tensors `round(w + e + alpha * S)` without mutating state."""
        selected = [self.entry_by_name[n] for n in names] if names is not None else list(self.entries)
        out: dict[str, torch.Tensor] = {}
        for e in selected:
            name = e.name
            s_np = direction_cpu[name].detach().cpu().numpy().astype(np.float64, copy=False)
            wanted64 = self.stored[name].astype(np.float64) + self._get_remainder(name) + float(alpha) * s_np
            if not np.isfinite(wanted64).all():
                raise ValueError(f'non-finite preview value in {name}')
            w32 = wanted64.astype('<f4')
            if e.native_type == 'bf16':
                _, dec = _bf16_round_u2_numpy(w32)
                out[name] = torch.from_numpy(dec).to(device=device, dtype=torch.float32)
            else:
                out[name] = torch.from_numpy(w32).to(device=device, dtype=torch.float32)
        return out

    def apply_and_install(
        self,
        gguf_path: Path,
        direction_cpu: Mapping[str, torch.Tensor],
        alpha: float,
        *,
        names: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Commit `w_{t+1} + e_{t+1} = w_t + e_t + alpha * S` into `gguf_path` via sparse page writes."""
        if not (math.isfinite(alpha) and alpha >= 0.0):
            raise ValueError(f'invalid step length alpha={alpha}')

        selected = [self.entry_by_name[n] for n in names] if names is not None else list(self.entries)
        tensors_changed = 0
        total_changed_values = 0
        max_conservation_err = 0.0
        group_dw_sq: dict[str, float] = {}
        group_w_sq: dict[str, float] = {}
        group_changed: dict[str, int] = {}
        per_tensor_dw_pct: dict[str, float] = {}

        fd = os.open(gguf_path, os.O_RDWR | os.O_CLOEXEC)
        try:
            for e in selected:
                name = e.name
                prev = self.stored[name]
                rem = self._get_remainder(name)
                s_np = direction_cpu[name].detach().cpu().numpy().astype(np.float64, copy=False)
                wanted64 = prev.astype(np.float64) + rem + float(alpha) * s_np
                if not np.isfinite(wanted64).all():
                    raise ValueError(f'non-finite updated weight in {name}')
                w32 = wanted64.astype('<f4')
                if e.native_type == 'bf16':
                    u2, stored_next = _bf16_round_u2_numpy(w32)
                    raw_bytes = u2.tobytes(order='C')
                else:
                    stored_next = w32
                    raw_bytes = stored_next.tobytes(order='C')
                rem_next = wanted64 - stored_next.astype(np.float64)
                # Lean Theorem (h3) exact conservation audit:
                cons_err = float(np.max(np.abs((stored_next.astype(np.float64) + rem_next) - wanted64)))
                if cons_err > max_conservation_err:
                    max_conservation_err = cons_err

                changed_mask = stored_next != prev
                n_chg = int(np.count_nonzero(changed_mask))
                if n_chg > 0:
                    tensors_changed += 1
                    total_changed_values += n_chg
                    if e.row_ids is not None:
                        item = 2 if e.native_type == 'bf16' else 4
                        row_bytes = e.shape[1] * item
                        arr_raw = u2 if e.native_type == 'bf16' else stored_next
                        for local_i, phys_row in enumerate(e.row_ids):
                            if np.any(changed_mask[local_i]):
                                off = e.offset_bytes + int(phys_row) * row_bytes
                                _write_exact(fd, off, memoryview(arr_raw[local_i].tobytes(order='C')))
                    else:
                        before_raw = os.pread(fd, e.nbytes, e.offset_bytes)
                        _write_changed_pages(fd, e.offset_bytes, before_raw, raw_bytes)

                dw = stored_next.astype(np.float64) - prev.astype(np.float64)
                dw_sq = float(np.einsum('i,i->', dw.ravel(), dw.ravel()))
                w_sq = float(np.einsum('i,i->', prev.astype(np.float64).ravel(), prev.astype(np.float64).ravel()))
                grp = tensor_group_of(name)
                group_dw_sq[grp] = group_dw_sq.get(grp, 0.0) + dw_sq
                group_w_sq[grp] = group_w_sq.get(grp, 0.0) + w_sq
                group_changed[grp] = group_changed.get(grp, 0) + n_chg
                per_tensor_dw_pct[name] = math.sqrt(dw_sq / max(w_sq, 1e-18)) * 100.0

                self.stored[name] = stored_next
                self._set_remainder(name, rem_next)
            os.fsync(fd)
        finally:
            os.close(fd)

        tot_dw_sq = sum(group_dw_sq.values())
        tot_w_sq = sum(group_w_sq.values())
        group_summary = {
            grp: dict(
                dw_over_w_pct=round(math.sqrt(group_dw_sq[grp] / max(group_w_sq[grp], 1e-18)) * 100.0, 5),
                dw_norm_share=round(group_dw_sq[grp] / max(tot_dw_sq, 1e-30), 5) if tot_dw_sq > 0.0 else 0.0,
                changed_values=int(group_changed[grp]),
            )
            for grp in sorted(group_dw_sq)
        }
        top_moved = sorted(per_tensor_dw_pct.items(), key=lambda kv: kv[1], reverse=True)[:10]
        return dict(
            eligible_tensors=len(self.entries),
            selected_tensors=len(selected),
            tensors_changed=tensors_changed,
            total_changed_values=total_changed_values,
            total_dw_over_w_pct=round(math.sqrt(tot_dw_sq / max(tot_w_sq, 1e-18)) * 100.0, 5),
            max_tensor_dw_over_w_pct=round(top_moved[0][1] if top_moved else 0.0, 5),
            max_tensor_name=top_moved[0][0] if top_moved else None,
            top_moved_tensors=[dict(name=k, dw_over_w_pct=round(v, 5)) for k, v in top_moved],
            group_summary=group_summary,
            max_error_feedback_conservation_err=max_conservation_err,
        )
