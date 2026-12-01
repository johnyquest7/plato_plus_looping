"""Clean Medical QA Training Data & Compact MedGemma-4B PCA-128 Teacher Cache Builder.

Strictly uses public medical QA training splits (MedQA-USMLE train + optional MedMCQA train),
deduplicates against all held-out test benchmarks, balances option letters uniformly (25/25/25/25)
via deterministic cyclic choice rotation, and caches compact bfloat16 rank-128 PCA teacher states
at l_T in {24, 28} over the final 16 decision tokens (~20 MB total for 2,400 vignettes).
"""

from __future__ import annotations

import gc
import json
import random
import re
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from tqdm import tqdm

from plato_loop.med_eval import (
    LETTERS,
    MedicalMCQ,
    _get_option_token_ids,
    format_mcq_prompt,
    load_medqa_usmle,
    load_mmlu_medical,
    rotate_mcq_choices,
)
from plato_loop.models import (
    DEFAULT_STUDENT_ID,
    DEFAULT_TEACHER_ID,
    capture_layers_context,
    load_model_and_tokenizer,
)
from plato_loop.procrustes import ProcrustesMap, fit_procrustes


def _normalize_question_key(text: str) -> str:
    """Canonical lowercase alphanumeric fingerprint for strict train/test deduplication."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()[:160]


def collect_eval_question_fingerprints() -> set[str]:
    """Collect fingerprints of held-out MedQA-USMLE test and MMLU-Medical test questions."""
    fps: set[str] = set()
    for it in load_medqa_usmle(split="test", max_samples=None):
        fps.add(_normalize_question_key(it.question))
    for items in load_mmlu_medical().values():
        for it in items:
            fps.add(_normalize_question_key(it.question))
    return fps


def load_medmcqa_train(max_samples: int = 800, seed: int = 42) -> list[MedicalMCQ]:
    """Load clean 4-option clinical MCQs from openlifescienceai/medmcqa (train split)."""
    if max_samples <= 0:
        return []
    ds = load_dataset("openlifescienceai/medmcqa", split="train")
    rng = random.Random(seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)

    items: list[MedicalMCQ] = []
    for idx in indices:
        row = ds[idx]
        cop = row.get("cop")
        if cop not in (0, 1, 2, 3):
            continue
        q = str(row.get("question", "")).strip()
        opts = [str(row.get(k, "")).strip() for k in ("opa", "opb", "opc", "opd")]
        if len(q) < 25 or any(len(o) == 0 for o in opts):
            continue
        items.append(
            MedicalMCQ(
                qid=f"medmcqa_tr_{idx:06d}",
                benchmark="medmcqa_train",
                question=q,
                choices=tuple(opts),
                answer_idx=int(cop),
            )
        )
        if len(items) >= max_samples:
            break
    return items


def balance_mcq_letter_distribution(
    items: Sequence[MedicalMCQ],
    seed: int = 42,
) -> list[MedicalMCQ]:
    """Deterministically rotate option order so gold answers are exact 25/25/25/25 across A/B/C/D."""
    rng = random.Random(seed)
    n = len(items)
    target_letters = [i % 4 for i in range(n)]
    rng.shuffle(target_letters)

    balanced: list[MedicalMCQ] = []
    for item, target_idx in zip(items, target_letters):
        shift = (target_idx - item.answer_idx) % 4
        rot = rotate_mcq_choices(item, shift)
        # Keep clean qid without _rot suffix ambiguity
        balanced.append(
            MedicalMCQ(
                qid=item.qid,
                benchmark=item.benchmark,
                question=rot.question,
                choices=rot.choices,
                answer_idx=rot.answer_idx,
            )
        )
    return balanced


def build_clean_medqa_train_split(
    *,
    max_medqa: int = 2400,
    max_medmcqa: int = 0,
    seed: int = 42,
    deduplicate_against_eval: bool = True,
) -> list[MedicalMCQ]:
    """Load, deduplicate, shuffle, and letter-balance public medical QA training vignettes."""
    rng = random.Random(seed)
    raw_items: list[MedicalMCQ] = list(load_medqa_usmle(split="train", max_samples=None))
    rng.shuffle(raw_items)
    raw_items = raw_items[:max_medqa]

    if max_medmcqa > 0:
        raw_items.extend(load_medmcqa_train(max_samples=max_medmcqa, seed=seed))

    eval_fps = collect_eval_question_fingerprints() if deduplicate_against_eval else set()
    seen_train: set[str] = set()
    clean: list[MedicalMCQ] = []
    dropped_overlap = 0
    for it in raw_items:
        fp = _normalize_question_key(it.question)
        if fp in eval_fps or fp in seen_train:
            dropped_overlap += 1
            continue
        seen_train.add(fp)
        clean.append(it)

    rng.shuffle(clean)
    balanced = balance_mcq_letter_distribution(clean, seed=seed)
    dist = [sum(1 for x in balanced if x.answer_idx == i) for i in range(4)]
    print(
        f"[MedQAData] Prepared {len(balanced)} clean balanced training vignettes "
        f"(dropped {dropped_overlap} dup/overlap, gold A/B/C/D={dist})"
    )
    return balanced


@torch.no_grad()
def build_teacher_plato_cache(
    cache_dir: str | Path,
    *,
    teacher_id: str = DEFAULT_TEACHER_ID,
    student_id: str = DEFAULT_STUDENT_ID,
    max_medqa: int = 2400,
    max_medmcqa: int = 0,
    teacher_layers: Sequence[int] = (24, 28),
    student_layer: int = 16,
    cal_samples: int = 300,
    last_k_tokens: int = 16,
    pca_dim: int = 128,
    max_length: int = 1024,
    batch_size: int = 8,
    hf_token: Optional[str] = None,
    seed: int = 42,
) -> dict:
    """Build compact bfloat16 teacher PCA-128 cache + closed-form Procrustes maps for Phase 2/3.

    Sequential teacher -> student execution keeps peak VRAM ~9 GB on L4.
    Stores cache strictly in ephemeral local/Colab `cache_dir` (never pushed to GitHub).
    """
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    cache_file = cdir / "medqa_plato_cache.pt"
    meta_file = cdir / "cache_meta.json"

    if cache_file.exists() and meta_file.exists():
        print("[PlatoCache] Reusing existing cached teacher states and Procrustes maps.")
        return json.loads(meta_file.read_text(encoding="utf-8"))

    train_items = build_clean_medqa_train_split(
        max_medqa=max_medqa,
        max_medmcqa=max_medmcqa,
        seed=seed,
        deduplicate_against_eval=True,
    )

    # --- Step 1: Load Teacher (MedGemma-4B chat), extract calibration + all train states ---
    print(f"[PlatoCache] Loading teacher {teacher_id}...")
    t_model, t_tok = load_model_and_tokenizer(teacher_id, hf_token=hf_token)
    t_device = next(t_model.parameters()).device
    t_tok.padding_side = "left"
    opt_ids = _get_option_token_ids(t_tok, n_options=4)

    prompts = [format_mcq_prompt(it, prompt_style="chat", tokenizer=t_tok) for it in train_items]
    # Canonical single-token ID for each answer letter (' A', ' B', ' C', ' D')
    gold_letter_tok_ids = [t_tok.encode(f" {let}", add_special_tokens=False)[-1] for let in LETTERS]

    n_cal = min(cal_samples, len(train_items))
    cal_t_chunks: dict[int, list[np.ndarray]] = {l: [] for l in teacher_layers}
    # Store full-dim tail states temporarily on CPU float32 only during PCA encoding (2400*16*2560*2 ~ 196 MB bf16)
    all_t_tails_bf16: dict[int, list[torch.Tensor]] = {l: [] for l in teacher_layers}
    all_input_ids: list[torch.Tensor] = []
    all_gold_idx: list[int] = []
    all_gold_tok: list[int] = []
    all_teacher_correct: list[bool] = []
    all_teacher_pred: list[int] = []

    for start in tqdm(range(0, len(prompts), batch_size), desc="Extracting MedGemma-4B (chat) states"):
        batch_prompts = prompts[start : start + batch_size]
        batch_items = train_items[start : start + batch_size]
        enc = t_tok(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(t_device)

        store: dict[int, torch.Tensor] = {}
        with capture_layers_context(t_model, teacher_layers, store, detach=True, to_cpu=False):
            out = t_model(**enc, use_cache=False)

        last_logits = out.logits[:, -1, :].float()
        score_mat = torch.stack([last_logits[:, ids].max(dim=-1).values for ids in opt_ids], dim=-1)
        preds = score_mat.argmax(dim=-1).cpu().tolist()

        seq_len = enc["input_ids"].shape[1]
        k_eff = min(last_k_tokens, seq_len)

        for b_idx, it in enumerate(batch_items):
            # Strip left-padding for compact per-sample input_ids storage
            attn = enc["attention_mask"][b_idx]
            valid_ids = enc["input_ids"][b_idx][attn == 1].cpu().to(torch.int32)
            all_input_ids.append(valid_ids)
            all_gold_idx.append(int(it.answer_idx))
            all_gold_tok.append(int(gold_letter_tok_ids[it.answer_idx]))
            all_teacher_pred.append(int(preds[b_idx]))
            all_teacher_correct.append(bool(preds[b_idx] == it.answer_idx))

        for l in teacher_layers:
            # Left-padded so last k_eff tokens are always valid non-pad tokens
            tail_bf16 = store[l][:, -k_eff:, :].to(dtype=torch.bfloat16).cpu()
            # Pad leading dim to exact last_k_tokens if prompt was somehow shorter than last_k_tokens
            if k_eff < last_k_tokens:
                pad = torch.zeros((tail_bf16.shape[0], last_k_tokens - k_eff, tail_bf16.shape[-1]), dtype=torch.bfloat16)
                tail_bf16 = torch.cat([pad, tail_bf16], dim=1)
            all_t_tails_bf16[l].append(tail_bf16)

            if start < n_cal:
                take = min(len(batch_items), n_cal - start)
                cal_t_chunks[l].append(tail_bf16[:take].float().numpy().reshape(-1, tail_bf16.shape[-1]))

    teacher_train_acc = float(np.mean(all_teacher_correct))
    print(f"[PlatoCache] MedGemma-4B (chat) train accuracy: {teacher_train_acc*100:.1f}% ({sum(all_teacher_correct)}/{len(all_teacher_correct)})")

    del t_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- Step 2: Load Student (Gemma-3-1B chat) on calibration slice ONLY to fit Procrustes maps ---
    print(f"[PlatoCache] Loading student {student_id} to calibrate Procrustes maps (l_T -> l_S={student_layer})...")
    s_model, s_tok = load_model_and_tokenizer(student_id, hf_token=hf_token)
    s_device = next(s_model.parameters()).device
    s_tok.padding_side = "left"

    cal_s_chunks: list[np.ndarray] = []
    for start in tqdm(range(0, n_cal, batch_size), desc=f"Extracting Gemma-3-1B l_{student_layer} calibration"):
        batch_prompts = prompts[start : min(n_cal, start + batch_size)]
        enc = s_tok(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(s_device)
        store = {}
        with capture_layers_context(s_model, [student_layer], store, detach=True, to_cpu=False):
            s_model(**enc, use_cache=False)

        seq_len = enc["input_ids"].shape[1]
        k_eff = min(last_k_tokens, seq_len)
        tail = store[student_layer][:, -k_eff:, :].float().cpu()
        if k_eff < last_k_tokens:
            pad = torch.zeros((tail.shape[0], last_k_tokens - k_eff, tail.shape[-1]), dtype=torch.float32)
            tail = torch.cat([pad, tail], dim=1)
        cal_s_chunks.append(tail.numpy().reshape(-1, tail.shape[-1]))

    del s_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    y_cal = np.concatenate(cal_s_chunks, axis=0)

    # --- Step 3: Fit closed-form Procrustes (pca_dim=128) & compress all teacher states to bf16 PCA ---
    map_stats: dict[str, dict] = {}
    pca_states_bf16: dict[int, torch.Tensor] = {}

    for l_t in teacher_layers:
        x_cal = np.concatenate(cal_t_chunks[l_t], axis=0)
        pmap = fit_procrustes(x_cal, y_cal, pca_dim=pca_dim, scale_mode="norm_match")
        pmap.save(cdir / f"procrustes_t{l_t}_s{student_layer}_pca{pca_dim}")
        map_stats[f"t{l_t}_s{student_layer}"] = pmap.fit_stats or {}
        print(
            f"[PlatoCache] Fitted (l_T={l_t} -> l_S={student_layer}, pca={pca_dim}): "
            f"cos={pmap.fit_stats['calibration_mean_cosine']:.3f}, "
            f"var_T={pmap.fit_stats['donor_var_explained']*100:.1f}%, "
            f"var_S={pmap.fit_stats['recipient_var_explained']*100:.1f}%"
        )

        # Compress all (N, K, d_T) teacher states into compact (N, K, pca_dim) bfloat16
        full_t = torch.cat(all_t_tails_bf16[l_t], dim=0).float()  # (N, K, d_T)
        mu_d = torch.tensor(pmap.mu_donor, dtype=torch.float32)
        p_d = torch.tensor(pmap.donor_pca, dtype=torch.float32)  # (d_T, k)
        z_t = ((full_t - mu_d) @ p_d).to(dtype=torch.bfloat16)  # (N, K, pca_dim)
        pca_states_bf16[int(l_t)] = z_t
        del full_t, all_t_tails_bf16[l_t]

    torch.save(
        {
            "input_ids": all_input_ids,
            "gold_idx": torch.tensor(all_gold_idx, dtype=torch.long),
            "gold_tok": torch.tensor(all_gold_tok, dtype=torch.long),
            "teacher_correct": torch.tensor(all_teacher_correct, dtype=torch.bool),
            "teacher_pred": torch.tensor(all_teacher_pred, dtype=torch.long),
            "teacher_pca_states": pca_states_bf16,
            "option_token_ids": opt_ids,
            "last_k_tokens": int(last_k_tokens),
            "pca_dim": int(pca_dim),
            "student_layer": int(student_layer),
            "teacher_layers": [int(x) for x in teacher_layers],
        },
        cache_file,
    )

    meta = {
        "teacher_id": teacher_id,
        "student_id": student_id,
        "n_train": len(all_input_ids),
        "teacher_train_accuracy": teacher_train_acc,
        "teacher_correct_count": int(sum(all_teacher_correct)),
        "last_k_tokens": int(last_k_tokens),
        "pca_dim": int(pca_dim),
        "student_layer": int(student_layer),
        "teacher_layers": [int(x) for x in teacher_layers],
        "procrustes_fit_stats": map_stats,
    }
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    size_mb = cache_file.stat().st_size / (1024 * 1024)
    print(f"[PlatoCache] Saved compact cache ({size_mb:.1f} MB).")
    return meta
