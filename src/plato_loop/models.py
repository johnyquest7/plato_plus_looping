"""Model loaders, text-layer resolution, tokenizer verification, and residual-stream hooks.

Supports:
- Student (Recipient): google/gemma-3-1b-it (Gemma3ForCausalLM, 26 text layers, d=1152)
- Teacher (Donor):     google/medgemma-1.5-4b-it (Gemma3ForConditionalGeneration, 34 text layers, d=2560)
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Optional, Sequence

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:  # pragma: no cover
    AutoModelForImageTextToText = None  # type: ignore

DEFAULT_TEACHER_ID = "google/medgemma-1.5-4b-it"
DEFAULT_STUDENT_ID = "google/gemma-3-1b-it"


def disable_broken_torchao_in_peft() -> None:
    """Guard against runtimes shipping outdated torchao that crashes newer peft."""
    try:
        import peft.import_utils as piu

        try:
            piu.is_torchao_available()
        except ImportError:
            piu.is_torchao_available = lambda: False
            try:
                import peft.tuners.lora.torchao as plt_ao

                plt_ao.is_torchao_available = lambda: False
            except Exception:
                pass
    except Exception:
        pass


def get_text_layers(model: nn.Module) -> nn.ModuleList:
    """Resolve the transformer decoder ModuleList across Gemma 3 text & multimodal wrappers."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model

    candidate_paths = [
        ("model", "language_model", "layers"),       # Gemma3ForConditionalGeneration (transformers >=4.51)
        ("language_model", "model", "layers"),       # Gemma3ForConditionalGeneration (transformers 4.50)
        ("language_model", "layers"),
        ("model", "layers"),                         # Gemma3ForCausalLM / Llama / Qwen
        ("transformer", "h"),
        ("layers",),                                 # Toy test models
    ]
    for path in candidate_paths:
        obj = base
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and isinstance(obj, nn.ModuleList) and len(obj) > 0:
            return obj

    raise AttributeError(
        f"Could not locate decoder layers on model type {type(base).__name__}."
    )


def get_text_config(model: nn.Module):
    """Return text_config for multimodal models or config for text-only models."""
    cfg = model.config
    return getattr(cfg, "text_config", cfg)


def load_model_and_tokenizer(
    model_id: str,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device_map: str | dict = "auto",
    hf_token: Optional[str] = None,
    attn_implementation: Optional[str] = None,
):
    """Load Gemma3ForConditionalGeneration (MedGemma 4B) or Gemma3ForCausalLM (Gemma 3 1B)."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    kwargs: dict = {
        "torch_dtype": dtype,
        "device_map": device_map,
        "token": hf_token,
    }
    if attn_implementation is not None:
        kwargs["attn_implementation"] = attn_implementation

    is_multimodal_medgemma = "medgemma" in model_id.lower() and "text" not in model_id.lower()
    if is_multimodal_medgemma and AutoModelForImageTextToText is not None:
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    else:
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        except ValueError:
            if AutoModelForImageTextToText is None:
                raise
            model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)

    model.eval()
    return model, tokenizer


def verify_shared_tokenizer(tok_teacher, tok_student) -> dict:
    """Verify exact 1-to-1 tokenizer identity on medical terminology."""
    t_vocab = tok_teacher.get_vocab()
    s_vocab = tok_student.get_vocab()
    vocab_exact_match = (len(t_vocab) == len(s_vocab)) and (t_vocab == s_vocab)

    test_phrases = [
        "Metformin is a first-line biguanide for type 2 diabetes mellitus.",
        "Acute ST-elevation myocardial infarction requires emergent percutaneous coronary intervention.",
        "Methotrexate inhibits dihydrofolate reductase and requires folic acid supplementation.",
        "Elevated serum lipase and epigastric pain radiating to the back suggest acute pancreatitis.",
    ]
    mismatches = []
    for text in test_phrases:
        t_ids = tok_teacher.encode(text, add_special_tokens=False)
        s_ids = tok_student.encode(text, add_special_tokens=False)
        if t_ids != s_ids:
            mismatches.append({"text": text, "teacher_ids": t_ids, "student_ids": s_ids})

    return {
        "teacher_vocab_size": len(t_vocab),
        "student_vocab_size": len(s_vocab),
        "vocab_exact_match": vocab_exact_match,
        "medical_encoding_exact_match": len(mismatches) == 0,
        "mismatches": mismatches,
    }


def unpack_layer_output(output):
    """Handle both tuple outputs (hidden_states, ...) and bare Tensor outputs from decoder layers."""
    if isinstance(output, tuple):
        return output[0], True
    return output, False


def repack_layer_output(output, new_hidden: torch.Tensor, was_tuple: bool):
    if was_tuple:
        return (new_hidden,) + output[1:]
    return new_hidden


@contextmanager
def capture_layers_context(
    model: nn.Module,
    layer_indices: Sequence[int],
    store: dict[int, torch.Tensor],
    *,
    detach: bool = True,
    to_cpu: bool = False,
) -> Iterator[None]:
    """Forward-hook context manager capturing post-layer residual hidden states."""
    layers = get_text_layers(model)
    handles = []

    def _make_hook(idx: int):
        def _hook(_module, _inputs, output):
            hidden, _ = unpack_layer_output(output)
            h = hidden.detach() if detach else hidden
            if to_cpu:
                h = h.float().cpu()
            store[idx] = h
        return _hook

    for idx in layer_indices:
        handles.append(layers[idx].register_forward_hook(_make_hook(idx)))

    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def swap_layer_state_context(
    model: nn.Module,
    layer_idx: int,
    positions: Sequence[int],
    replacement_vectors: torch.Tensor,
) -> Iterator[None]:
    """Plato's Key causal intervention: overwrite hidden_states[b, positions[b], :] at layer_idx."""
    layers = get_text_layers(model)

    def _hook(_module, _inputs, output):
        hidden, was_tuple = unpack_layer_output(output)
        patched = hidden.clone()
        rep = replacement_vectors.to(device=patched.device, dtype=patched.dtype)
        for b_idx, pos in enumerate(positions):
            patched[b_idx, pos, :] = rep[b_idx]
        return repack_layer_output(output, patched, was_tuple)

    handle = layers[layer_idx].register_forward_hook(_hook)
    try:
        yield
    finally:
        handle.remove()
