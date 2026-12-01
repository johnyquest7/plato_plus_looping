"""Generalized K-Pass Looped Gemma-3 Controller with Plato's Key Geometric Bridges.

Splits a decoder stack (e.g. Gemma-3-1B-IT, 26 layers) into:
- Prelude:          layers [0 .. loop_start - 1]
- Recurrent Block:  layers [loop_start .. loop_end], executed K >= 1 times
- Coda:             layers [loop_end + 1 .. L - 1]

Supports all Phase 1-3 experimental mechanisms:
- Bridge modes:
    * 'identity'   : direct residual re-entry (h_prev)
    * 'norm_only'  : per-token RMS norm matching to prelude h_start (no rotation)
    * 'procrustes' : closed-form Orthogonal Procrustes rotation + scale (l_end -> l_{start-1})
- Prelude input injection: h_reentry = (1 - alpha) * h_start + alpha * bridge(h_prev)
- Arbitrary loop depth K >= 1 with isolated per-pass DynamicCache for generation
- Exit gating: 'fixed' (zero-shot sweeps), 'sigmoid' (warm-started positive gate), or 'tanh'
- Optional learnable pass embeddings (pass_embed[k]) so shared layers distinguish Pass 1 vs Pass k>=2
- Optional Pass-2-only PEFT adapter mode (Pass 1 runs frozen base model; LoRA activates on Pass >= 2)
- Optional recording of intermediate pass states (for deep supervision or Pass-2 cross-model Plato loss)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from plato_loop.models import (
    capture_layers_context,
    get_text_config,
    get_text_layers,
    repack_layer_output,
    unpack_layer_output,
)
from plato_loop.procrustes import ProcrustesMap, fit_procrustes

try:
    from transformers.cache_utils import DynamicCache
except ImportError:  # pragma: no cover
    DynamicCache = None  # type: ignore

BridgeMode = Literal["procrustes", "identity", "norm_only"]
GateMode = Literal["fixed", "sigmoid", "tanh"]


def _make_loop_kv_cache(past_key_values, text_config):
    """Create an isolated KV cache for an extra recurrent pass so layer indices never collide."""
    if past_key_values is None or DynamicCache is None:
        return None
    try:
        return DynamicCache(config=text_config)
    except TypeError:
        return DynamicCache()


def _set_adapter_enabled(model: nn.Module, enabled: bool) -> None:
    """Safely toggle PEFT LoRA adapters when present."""
    if enabled:
        if hasattr(model, "enable_adapter_layers"):
            model.enable_adapter_layers()
    else:
        if hasattr(model, "disable_adapter_layers"):
            model.disable_adapter_layers()


class LoopedGemmaController(nn.Module):
    """Hook-based K-pass recurrent middle-block controller with Plato's Key geometric bridges."""

    def __init__(
        self,
        model: nn.Module,
        *,
        loop_start: int = 6,
        loop_end: int = 14,
        num_passes: int = 2,
        max_passes: int = 4,
        bridge_mode: BridgeMode = "procrustes",
        procrustes_map: Optional[ProcrustesMap] = None,
        reentry_alpha: float = 1.0,
        gate_mode: GateMode = "fixed",
        fixed_out_blend: float = 0.25,
        init_gate_prob: float = 0.35,
        use_pass_embeddings: bool = False,
        pass2_only_adapter: bool = False,
        record_layer_idx: Optional[int] = None,
        d_model: Optional[int] = None,
    ) -> None:
        super().__init__()
        if num_passes < 1:
            raise ValueError(f"num_passes must be >= 1, got {num_passes}")
        if max_passes < num_passes:
            max_passes = num_passes

        self.model = model
        self.loop_start = int(loop_start)
        self.loop_end = int(loop_end)
        self.num_passes = int(num_passes)
        self.max_passes = int(max_passes)
        self.bridge_mode: BridgeMode = bridge_mode
        self.reentry_alpha = float(reentry_alpha)
        self.gate_mode: GateMode = gate_mode
        self.fixed_out_blend = float(fixed_out_blend)
        self.use_pass_embeddings = bool(use_pass_embeddings)
        self.pass2_only_adapter = bool(pass2_only_adapter)
        self.record_layer_idx = record_layer_idx

        if d_model is None:
            d_model = int(getattr(get_text_config(model), "hidden_size"))
        self.d_model = d_model

        # Exit gate parameter
        if gate_mode == "sigmoid":
            p = min(max(float(init_gate_prob), 1e-3), 1.0 - 1e-3)
            init_logit = math.log(p / (1.0 - p))
        else:
            init_logit = 0.0
        self.out_gate = nn.Parameter(torch.full((d_model,), init_logit, dtype=torch.float32))

        # Optional per-pass embeddings added at loop_start for pass k = 0 .. max_passes-1
        if self.use_pass_embeddings:
            self.pass_embeddings = nn.Parameter(torch.zeros((self.max_passes, d_model), dtype=torch.float32))
        else:
            self.register_parameter("pass_embeddings", None)

        # Geometric bridge buffers
        if bridge_mode == "procrustes":
            if procrustes_map is None:
                raise ValueError("procrustes_map is required when bridge_mode='procrustes'")
            self.register_buffer("mu_src", torch.tensor(procrustes_map.mu_donor, dtype=torch.float32))
            self.register_buffer("mu_dst", torch.tensor(procrustes_map.mu_recipient, dtype=torch.float32))
            self.register_buffer("rot", torch.tensor(procrustes_map.rotation, dtype=torch.float32))
            self.register_buffer("scale", torch.tensor(float(procrustes_map.scale), dtype=torch.float32))
        else:
            self.register_buffer("mu_src", torch.zeros(d_model, dtype=torch.float32))
            self.register_buffer("mu_dst", torch.zeros(d_model, dtype=torch.float32))
            self.register_buffer("rot", torch.eye(d_model, dtype=torch.float32))
            self.register_buffer("scale", torch.tensor(1.0, dtype=torch.float32))

        self._handles: list = []
        self._in_loop_pass: bool = False
        self._enabled: bool = True
        self._captured_h_in: Optional[torch.Tensor] = None
        self._captured_layer_calls: dict[int, tuple[tuple, dict]] = {}
        self._loop_kv_caches: dict[int, object] = {}
        # Recorded per-pass hidden states (pass_idx -> Tensor) when record_layer_idx is set
        self.recorded_pass_states: dict[int, torch.Tensor] = {}
        # Always stores final-block output of each pass (0 = Pass 1, ..., K-1 = Pass K)
        self.recorded_exit_states: dict[int, torch.Tensor] = {}

    def set_num_passes(self, num_passes: int) -> None:
        if num_passes < 1:
            raise ValueError(f"num_passes must be >= 1, got {num_passes}")
        self.num_passes = int(num_passes)
        self.reset_cache()

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)

    def own_parameters(self) -> list[nn.Parameter]:
        """Return only parameters owned by the controller (excluding self.model)."""
        params: list[nn.Parameter] = [self.out_gate]
        if self.pass_embeddings is not None:
            params.append(self.pass_embeddings)
        return [p for p in params if p.requires_grad]

    def reset_cache(self) -> None:
        self._loop_kv_caches.clear()

    def clear_recorded_states(self) -> None:
        self.recorded_pass_states.clear()
        self.recorded_exit_states.clear()

    def bridge(self, h_prev: torch.Tensor, h_start: torch.Tensor) -> torch.Tensor:
        """Map layer `loop_end` output back into layer `loop_start` input space."""
        if self.bridge_mode == "procrustes":
            h_f32 = h_prev.float()
            mapped = self.scale * ((h_f32 - self.mu_src) @ self.rot) + self.mu_dst
            mapped = mapped.to(dtype=h_prev.dtype)
        elif self.bridge_mode == "norm_only":
            # Match per-token RMS magnitude of layer loop_start-1 without rotating direction
            rms_src = torch.sqrt(torch.mean(h_prev.float().pow(2), dim=-1, keepdim=True) + 1e-6)
            rms_dst = torch.sqrt(torch.mean(h_start.float().pow(2), dim=-1, keepdim=True) + 1e-6)
            mapped = (h_prev.float() * (rms_dst / rms_src.clamp_min(1e-5))).to(dtype=h_prev.dtype)
        else:
            mapped = h_prev

        if self.reentry_alpha >= 1.0:
            return mapped
        if self.reentry_alpha <= 0.0:
            return h_start
        return (1.0 - self.reentry_alpha) * h_start + self.reentry_alpha * mapped

    def effective_gate(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.gate_mode == "fixed":
            return torch.full((self.d_model,), self.fixed_out_blend, device=device, dtype=dtype)
        if self.gate_mode == "sigmoid":
            return torch.sigmoid(self.out_gate).to(device=device, dtype=dtype)
        return torch.tanh(self.out_gate).to(device=device, dtype=dtype)

    def gate_stats(self) -> dict:
        with torch.no_grad():
            if self.gate_mode == "fixed":
                return {
                    "gate_mode": "fixed",
                    "mean_abs_gate": float(abs(self.fixed_out_blend)),
                    "max_abs_gate": float(abs(self.fixed_out_blend)),
                    "mean_signed_gate": float(self.fixed_out_blend),
                }
            eff = torch.sigmoid(self.out_gate) if self.gate_mode == "sigmoid" else torch.tanh(self.out_gate)
            return {
                "gate_mode": self.gate_mode,
                "mean_abs_gate": float(eff.abs().mean().item()),
                "max_abs_gate": float(eff.abs().max().item()),
                "mean_signed_gate": float(eff.mean().item()),
            }

    def attach(self) -> "LoopedGemmaController":
        """Attach pre/post hooks to layers[loop_start..loop_end]."""
        self.detach()
        layers = get_text_layers(self.model)
        text_cfg = get_text_config(self.model)

        for idx in range(self.loop_start, self.loop_end + 1):
            def _make_pre_hook(layer_i: int):
                def _pre_hook(_module, args, kwargs):
                    if (not self._enabled) or self._in_loop_pass:
                        return None

                    if layer_i == self.loop_start:
                        self.clear_recorded_states()
                        h_in = args[0] if len(args) > 0 else kwargs["hidden_states"]
                        self._captured_h_in = h_in

                        # Reset per-pass KV caches on every new prefill
                        pkv = kwargs.get("past_key_values")
                        if pkv is None:
                            self._loop_kv_caches.clear()
                        else:
                            cache_pos = kwargs.get("cache_position")
                            is_prefill = (h_in.shape[1] > 1) or (
                                cache_pos is not None and int(cache_pos[0].item()) == 0
                            )
                            if is_prefill or len(self._loop_kv_caches) < max(0, self.num_passes - 1):
                                self._loop_kv_caches = {
                                    p_idx: _make_loop_kv_cache(pkv, text_cfg)
                                    for p_idx in range(1, self.num_passes)
                                }

                        # If Pass-2-only adapter mode is enabled, disable LoRA during Pass 1
                        if self.pass2_only_adapter:
                            _set_adapter_enabled(self.model, False)

                    self._captured_layer_calls[layer_i] = (args[1:], dict(kwargs))

                    # Optional pass-0 embedding on Pass 1 entry
                    if layer_i == self.loop_start and self.pass_embeddings is not None:
                        h_in = args[0] if len(args) > 0 else kwargs["hidden_states"]
                        pe = self.pass_embeddings[0].to(device=h_in.device, dtype=h_in.dtype)
                        h_mod = h_in + pe
                        if len(args) > 0:
                            return (h_mod,) + args[1:], kwargs
                        new_kw = dict(kwargs)
                        new_kw["hidden_states"] = h_mod
                        return args, new_kw
                    return None

                return _pre_hook

            self._handles.append(
                layers[idx].register_forward_pre_hook(_make_pre_hook(idx), with_kwargs=True)
            )

            # Optional intermediate layer capture on Pass 1
            if self.record_layer_idx is not None and idx == self.record_layer_idx:
                def _record_p1_hook(_module, _inputs, output):
                    if (not self._enabled) or self._in_loop_pass:
                        return None
                    h_rec, _ = unpack_layer_output(output)
                    self.recorded_pass_states[0] = h_rec
                    return None

                self._handles.append(layers[idx].register_forward_hook(_record_p1_hook))

        def _loop_post_hook(_module, _inputs, output):
            if (not self._enabled) or self._in_loop_pass:
                return output
            if self._captured_h_in is None:
                return output

            h_pass1, was_tuple = unpack_layer_output(output)
            self.recorded_exit_states[0] = h_pass1

            # Restore adapters after Pass 1 if they were disabled for Pass-2-only LoRA
            if self.pass2_only_adapter:
                _set_adapter_enabled(self.model, True)

            if self.num_passes <= 1:
                self._captured_h_in = None
                self._captured_layer_calls.clear()
                return output

            h_start = self._captured_h_in
            h_prev = h_pass1

            self._in_loop_pass = True
            try:
                for pass_idx in range(1, self.num_passes):
                    h_cur = self.bridge(h_prev, h_start)
                    if self.pass_embeddings is not None:
                        emb_idx = min(pass_idx, self.pass_embeddings.shape[0] - 1)
                        h_cur = h_cur + self.pass_embeddings[emb_idx].to(device=h_cur.device, dtype=h_cur.dtype)

                    for layer_i in range(self.loop_start, self.loop_end + 1):
                        extra_args, saved_kw = self._captured_layer_calls[layer_i]
                        call_kw = dict(saved_kw)
                        call_kw.pop("hidden_states", None)
                        if "past_key_values" in call_kw and call_kw["past_key_values"] is not None:
                            call_kw["past_key_values"] = self._loop_kv_caches.get(pass_idx)
                        layer_out = layers[layer_i](h_cur, *extra_args, **call_kw)
                        h_cur, _ = unpack_layer_output(layer_out)
                        if self.record_layer_idx is not None and layer_i == self.record_layer_idx:
                            self.recorded_pass_states[pass_idx] = h_cur

                    h_prev = h_cur
                    self.recorded_exit_states[pass_idx] = h_prev
            finally:
                self._in_loop_pass = False
                self._captured_h_in = None
                self._captured_layer_calls.clear()

            h_final = h_prev
            gate = self.effective_gate(device=h_pass1.device, dtype=h_pass1.dtype)
            h_out = h_pass1 + gate * (h_final - h_pass1)
            return repack_layer_output(output, h_out, was_tuple)

        self._handles.append(layers[self.loop_end].register_forward_hook(_loop_post_hook))
        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        if self.pass2_only_adapter:
            _set_adapter_enabled(self.model, True)
        self._in_loop_pass = False
        self._captured_h_in = None
        self._captured_layer_calls.clear()
        self._loop_kv_caches.clear()
        self.clear_recorded_states()

    def save_controller(self, save_dir: str | Path) -> None:
        d = Path(save_dir)
        d.mkdir(parents=True, exist_ok=True)
        payload = {
            "loop_start": self.loop_start,
            "loop_end": self.loop_end,
            "num_passes": self.num_passes,
            "max_passes": self.max_passes,
            "bridge_mode": self.bridge_mode,
            "reentry_alpha": self.reentry_alpha,
            "gate_mode": self.gate_mode,
            "fixed_out_blend": self.fixed_out_blend,
            "use_pass_embeddings": self.use_pass_embeddings,
            "pass2_only_adapter": self.pass2_only_adapter,
            "d_model": self.d_model,
            "out_gate": self.out_gate.detach().cpu(),
            "mu_src": self.mu_src.detach().cpu(),
            "mu_dst": self.mu_dst.detach().cpu(),
            "rot": self.rot.detach().cpu(),
            "scale": self.scale.detach().cpu(),
        }
        if self.pass_embeddings is not None:
            payload["pass_embeddings"] = self.pass_embeddings.detach().cpu()
        torch.save(payload, d / "loop_controller.pt")

    @classmethod
    def load_onto_model(
        cls,
        model: nn.Module,
        save_dir: str | Path,
        device: Optional[torch.device] = None,
    ) -> "LoopedGemmaController":
        state = torch.load(Path(save_dir) / "loop_controller.pt", map_location="cpu", weights_only=True)
        pmap = None
        if state["bridge_mode"] == "procrustes":
            pmap = ProcrustesMap(
                mu_donor=state["mu_src"].numpy(),
                mu_recipient=state["mu_dst"].numpy(),
                rotation=state["rot"].numpy(),
                scale=float(state["scale"].item()),
            )
        ctrl = cls(
            model,
            loop_start=int(state["loop_start"]),
            loop_end=int(state["loop_end"]),
            num_passes=int(state.get("num_passes", 2)),
            max_passes=int(state.get("max_passes", 4)),
            bridge_mode=state["bridge_mode"],
            procrustes_map=pmap,
            reentry_alpha=float(state["reentry_alpha"]),
            gate_mode=state.get("gate_mode", "tanh"),
            fixed_out_blend=float(state.get("fixed_out_blend", 0.25)),
            use_pass_embeddings=bool(state.get("use_pass_embeddings", False)),
            pass2_only_adapter=bool(state.get("pass2_only_adapter", False)),
            d_model=int(state["d_model"]),
        )
        with torch.no_grad():
            ctrl.out_gate.copy_(state["out_gate"])
            if ctrl.pass_embeddings is not None and "pass_embeddings" in state:
                ctrl.pass_embeddings.copy_(state["pass_embeddings"])
        if device is not None:
            ctrl.to(device)
        ctrl.attach()
        return ctrl


@torch.no_grad()
def fit_self_procrustes_bridge(
    model: nn.Module,
    tokenizer,
    texts: Sequence[str],
    *,
    loop_start: int = 6,
    loop_end: int = 14,
    tokens_per_text: int = 32,
    max_length: int = 1024,
    pca_dim: Optional[int] = None,
    scale_mode: Literal["norm_match", "least_squares"] = "norm_match",
    seed: int = 42,
) -> ProcrustesMap:
    """Fit closed-form Self-Procrustes bridge mapping layer `loop_end` output -> layer `loop_start - 1` output."""
    if loop_start < 1:
        raise ValueError("loop_start must be >= 1 so layer loop_start - 1 defines the target input basis.")
    rng = np.random.default_rng(seed)
    device = next(model.parameters()).device

    src_layer = loop_end
    dst_layer = loop_start - 1
    src_chunks: list[np.ndarray] = []
    dst_chunks: list[np.ndarray] = []

    for txt in tqdm(texts, desc=f"Calibrating Self-Procrustes (l_{src_layer} -> l_{dst_layer})"):
        enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_length).to(device)
        store: dict[int, torch.Tensor] = {}
        with capture_layers_context(model, [dst_layer, src_layer], store, detach=True, to_cpu=False):
            model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)

        # Skip BOS token (position 0) where Gemma-3 exhibits an extreme attention-sink outlier
        h_src = store[src_layer][0, 1:, :].float().cpu().numpy()
        h_dst = store[dst_layer][0, 1:, :].float().cpu().numpy()
        if h_src.shape[0] == 0:
            continue
        if h_src.shape[0] > tokens_per_text:
            idx = np.sort(rng.choice(h_src.shape[0], size=tokens_per_text, replace=False))
            h_src = h_src[idx]
            h_dst = h_dst[idx]
        src_chunks.append(h_src)
        dst_chunks.append(h_dst)

    x_src = np.concatenate(src_chunks, axis=0)
    y_dst = np.concatenate(dst_chunks, axis=0)
    return fit_procrustes(x_src, y_dst, pca_dim=pca_dim, scale_mode=scale_mode)
