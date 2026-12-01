"""Phase 1D: Contender Permutation Audit + Cross-Model Plato's Key Sweep (MedGemma-4B chat -> Gemma-3-1B chat).

Part 1: 4-way cyclic option-permutation audit on the top Phase 1 zero-shot self-looping contenders,
        including the untested combination (procrustes_pca256 + prelude input injection reentry_alpha=0.25).
Part 2: Zero-shot cross-model Orthogonal Procrustes sweep from MedGemma-1.5-4B-IT (chat) into
        Gemma-3-1B-IT (chat) on 572 clinical board vignettes (MMLU Professional Medicine + MedQA-USMLE),
        identifying the optimal (l_T*, l_S*) clinical reasoning transfer pair for Phase 3.
"""

from __future__ import annotations

import gc
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from plato_loop.loop_controller import (
    LoopedGemmaController,
    fit_self_procrustes_bridge,
)
from plato_loop.med_eval import (
    LETTERS,
    MedicalMCQ,
    _get_option_token_ids,
    build_comparison_markdown,
    compare_runs_mcnemar,
    evaluate_medical_suite,
    evaluate_permutation_invariance,
    exact_mcnemar_pvalue,
    format_mcq_prompt,
    load_fast_medical_benchmarks,
    load_medqa_usmle,
    load_mmlu_medical,
    summarize_mcq_predictions,
)
from plato_loop.models import (
    DEFAULT_STUDENT_ID,
    DEFAULT_TEACHER_ID,
    capture_layers_context,
    get_text_layers,
    load_model_and_tokenizer,
    repack_layer_output,
    unpack_layer_output,
)
from plato_loop.procrustes import ProcrustesMap, fit_procrustes, make_control_map


def _build_permutation_subset(benchmarks: dict[str, list[MedicalMCQ]]) -> list[MedicalMCQ]:
    subset: list[MedicalMCQ] = []
    if "mmlu_professional_medicine" in benchmarks:
        subset.extend(benchmarks["mmlu_professional_medicine"][:120])
    if "medqa_usmle" in benchmarks:
        subset.extend(benchmarks["medqa_usmle"][:80])
    return subset


def run_exp1d_part1_contender_perm_audit(
    *,
    student_id: str = DEFAULT_STUDENT_ID,
    output_dir: str | Path = "results/phase1d_cross_plato/part1_perm_audit",
    hf_token: Optional[str] = None,
    batch_size: int = 8,
    max_length: int = 2048,
    seed: int = 42,
) -> dict:
    """Part 1: Full Fast Dev Suite + 200-Q 4-way cyclic permutation audit on Phase 1 zero-shot winners."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    benchmarks = load_fast_medical_benchmarks(medqa_samples=300)
    perm_subset = _build_permutation_subset(benchmarks)

    train_items = load_medqa_usmle(split="train", max_samples=180)
    cal_texts = [format_mcq_prompt(it, prompt_style="raw") for it in train_items]

    model, tokenizer = load_model_and_tokenizer(student_id, hf_token=hf_token)
    device = next(model.parameters()).device

    # Fit MedQA-train bridges
    bridge_full_6_14 = fit_self_procrustes_bridge(
        model, tokenizer, cal_texts,
        loop_start=6, loop_end=14, tokens_per_text=32, max_length=1024, pca_dim=None, seed=seed,
    )
    bridge_pca_6_14 = fit_self_procrustes_bridge(
        model, tokenizer, cal_texts,
        loop_start=6, loop_end=14, tokens_per_text=32, max_length=1024, pca_dim=256, seed=seed,
    )
    bridge_pca_8_16 = fit_self_procrustes_bridge(
        model, tokenizer, cal_texts,
        loop_start=8, loop_end=16, tokens_per_text=32, max_length=1024, pca_dim=256, seed=seed,
    )

    configs = [
        ("00_base_1b", None),
        (
            "01_identity_a050_b025",
            dict(loop_start=6, loop_end=14, bridge_mode="identity", procrustes_map=None, reentry_alpha=0.50, fixed_out_blend=0.25),
        ),
        (
            "02_procrustes_pca256_a100_b025",
            dict(loop_start=6, loop_end=14, bridge_mode="procrustes", procrustes_map=bridge_pca_6_14, reentry_alpha=1.00, fixed_out_blend=0.25),
        ),
        (
            "03_procrustes_full_a025_b025",
            dict(loop_start=6, loop_end=14, bridge_mode="procrustes", procrustes_map=bridge_full_6_14, reentry_alpha=0.25, fixed_out_blend=0.25),
        ),
        (
            "04_procrustes_pca256_a025_b025",
            dict(loop_start=6, loop_end=14, bridge_mode="procrustes", procrustes_map=bridge_pca_6_14, reentry_alpha=0.25, fixed_out_blend=0.25),
        ),
        (
            "05_procrustes_pca256_l8to16_a025_b025",
            dict(loop_start=8, loop_end=16, bridge_mode="procrustes", procrustes_map=bridge_pca_8_16, reentry_alpha=0.25, fixed_out_blend=0.25),
        ),
    ]

    results_by_name: dict[str, dict] = {}
    perm_by_name: dict[str, dict] = {}

    for run_name, cfg in configs:
        ctrl = None
        if cfg is not None:
            ctrl = LoopedGemmaController(
                model,
                loop_start=cfg["loop_start"],
                loop_end=cfg["loop_end"],
                num_passes=2,
                bridge_mode=cfg["bridge_mode"],
                procrustes_map=cfg["procrustes_map"],
                reentry_alpha=cfg["reentry_alpha"],
                gate_mode="fixed",
                fixed_out_blend=cfg["fixed_out_blend"],
            ).to(device).attach()

        res = evaluate_medical_suite(
            run_name, model, tokenizer, benchmarks,
            output_dir=out_dir, batch_size=batch_size, max_length=max_length, prompt_style="raw",
        )
        perm = evaluate_permutation_invariance(
            model, tokenizer, perm_subset,
            batch_size=batch_size, max_length=max_length, prompt_style="raw",
        )
        if ctrl is not None:
            ctrl.detach()

        results_by_name[run_name] = res
        perm_by_name[run_name] = perm
        print(
            f"  [Perm200:{run_name}] shift0={perm['shift0_accuracy']*100:.1f}% | "
            f"perm_mean={perm['permutation_mean_accuracy']*100:.1f}% (±{perm['permutation_std_accuracy']*100:.1f}%) | "
            f"maj={perm['majority_vote_accuracy']*100:.1f}% | consist={perm['full_consistency_rate']*100:.1f}%"
        )

    base_res = results_by_name["00_base_1b"]
    rows = []
    md_lines = [
        "# Phase 1D Part 1: Contender Permutation Audit (1,010 Qs + 200-Q 4-Way Cyclic Rotation)\n",
        "| Run | Macro Avg | Δ Macro | McNemar p | NLL ↓ | Letter Bias ↓ | Perm-Mean (200Q) ↑ | Perm Std ↓ | Maj-Vote ↑ | 4/4 Consist ↑ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for run_name, _ in configs:
        r = results_by_name[run_name]
        p = perm_by_name[run_name]
        if run_name == "00_base_1b":
            delta_s, pval_s = "—", "—"
            cmp = None
        else:
            cmp = compare_runs_mcnemar(base_res, r)
            sign = "+" if cmp["macro_delta_pts"] >= 0 else ""
            delta_s = f"{sign}{cmp['macro_delta_pts']:.2f}"
            pval_s = f"{cmp['overall_mcnemar_p']:.4f}"

        rows.append(
            {
                "run_name": run_name,
                "macro_avg": r["macro_avg_accuracy"],
                "mcnemar_vs_base": cmp,
                "nll": r["macro_mean_gold_nll"],
                "letter_bias": r["macro_letter_bias_l_inf"],
                "perm_200q": p,
            }
        )
        md_lines.append(
            f"| `{run_name}` | **{r['macro_avg_accuracy']*100:.1f}%** | {delta_s} | {pval_s} | "
            f"{r['macro_mean_gold_nll']:.3f} | {r['macro_letter_bias_l_inf']*100:.1f}% | "
            f"**{p['permutation_mean_accuracy']*100:.1f}%** | {p['permutation_std_accuracy']*100:.1f}% | "
            f"{p['majority_vote_accuracy']*100:.1f}% | {p['full_consistency_rate']*100:.1f}% |"
        )

    md = "\n".join(md_lines) + "\n"
    (out_dir / "perm_audit_table.md").write_text(md, encoding="utf-8")
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "student_id": student_id,
        "rows": rows,
    }
    (out_dir / "perm_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    build_comparison_markdown(
        out_dir,
        baseline_run_name="00_base_1b",
        title="Phase 1D Part 1 Full Benchmark Breakdown",
        out_filename="full_breakdown.md",
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


@torch.no_grad()
def _extract_tail_calibration_states(
    model,
    tokenizer,
    prompts: Sequence[str],
    layer_indices: Sequence[int],
    *,
    last_k_tokens: int = 16,
    batch_size: int = 4,
    max_length: int = 1536,
) -> dict[int, np.ndarray]:
    """Extract the last `last_k_tokens` residual states per prompt across `layer_indices` (exact 1-to-1 aligned across shared tokenizer)."""
    device = next(model.parameters()).device
    tokenizer.padding_side = "left"
    collected: dict[int, list[np.ndarray]] = {l: [] for l in layer_indices}

    for start in tqdm(range(0, len(prompts), batch_size), desc="Extracting tail calibration states", leave=False):
        batch = prompts[start : start + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)
        store: dict[int, torch.Tensor] = {}
        with capture_layers_context(model, layer_indices, store, detach=True, to_cpu=False):
            model(**enc, use_cache=False)

        seq_len = enc["input_ids"].shape[1]
        k = min(last_k_tokens, seq_len)
        for l in layer_indices:
            # Left-padded: last k positions are ALWAYS valid non-pad tokens!
            tail = store[l][:, -k:, :].float().cpu().numpy()  # (B, k, d)
            collected[l].append(tail.reshape(-1, tail.shape[-1]))

    return {l: np.concatenate(chunks, axis=0) for l, chunks in collected.items()}


@torch.no_grad()
def _extract_eval_final_states_and_preds(
    model,
    tokenizer,
    items: Sequence[MedicalMCQ],
    layer_indices: Sequence[int],
    *,
    prompt_style: str = "chat",
    batch_size: int = 8,
    max_length: int = 2048,
) -> tuple[dict[int, np.ndarray], list[dict]]:
    """Extract final-position decision states across `layer_indices` AND baseline predictions."""
    device = next(model.parameters()).device
    tokenizer.padding_side = "left"
    opt_ids = _get_option_token_ids(tokenizer, n_options=4)

    collected: dict[int, list[np.ndarray]] = {l: [] for l in layer_indices}
    records: list[dict] = []

    for start in tqdm(range(0, len(items), batch_size), desc="Extracting eval decision states", leave=False):
        batch = items[start : start + batch_size]
        prompts = [format_mcq_prompt(it, prompt_style=prompt_style, tokenizer=tokenizer) for it in batch]
        raw_lens = [len(tokenizer.encode(p, add_special_tokens=True)) for p in prompts]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)

        store: dict[int, torch.Tensor] = {}
        with capture_layers_context(model, layer_indices, store, detach=True, to_cpu=False):
            out = model(**enc, use_cache=False)

        last_logits = out.logits[:, -1, :].float()
        score_mat = torch.stack([last_logits[:, ids].max(dim=-1).values for ids in opt_ids], dim=-1)
        probs = F.softmax(score_mat, dim=-1).cpu().numpy()
        sorted_scores, _ = torch.sort(score_mat, dim=-1, descending=True)
        margins = (sorted_scores[:, 0] - sorted_scores[:, 1]).cpu().tolist()
        preds = score_mat.argmax(dim=-1).cpu().tolist()

        for l in layer_indices:
            collected[l].append(store[l][:, -1, :].float().cpu().numpy())

        for b_idx, it in enumerate(batch):
            p_vec = probs[b_idx]
            one_hot = np.zeros(4, dtype=np.float64)
            one_hot[it.answer_idx] = 1.0
            records.append(
                {
                    "qid": it.qid,
                    "benchmark": it.benchmark,
                    "gold": int(it.answer_idx),
                    "pred": int(preds[b_idx]),
                    "gold_prob": round(float(p_vec[it.answer_idx]), 5),
                    "margin": round(float(margins[b_idx]), 4),
                    "brier": round(float(np.mean((p_vec - one_hot) ** 2)), 5),
                    "truncated": bool(raw_lens[b_idx] > max_length),
                }
            )

    return {l: np.concatenate(chunks, axis=0) for l, chunks in collected.items()}, records


@torch.no_grad()
def _evaluate_with_final_token_injection(
    student_model,
    tokenizer,
    items: Sequence[MedicalMCQ],
    layer_s: int,
    mapped_vectors: np.ndarray,
    *,
    inject_blend: float = 1.0,
    prompt_style: str = "chat",
    batch_size: int = 8,
    max_length: int = 2048,
) -> list[dict]:
    """Inject mapped teacher vectors at student layer `layer_s` final token position (-1) and score MCQs."""
    device = next(student_model.parameters()).device
    tokenizer.padding_side = "left"
    opt_ids = _get_option_token_ids(tokenizer, n_options=4)
    layers = get_text_layers(student_model)

    records: list[dict] = []
    alpha = float(inject_blend)

    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        prompts = [format_mcq_prompt(it, prompt_style=prompt_style, tokenizer=tokenizer) for it in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)
        inj = torch.tensor(mapped_vectors[start : start + len(batch)], dtype=torch.float32, device=device)

        def _inject_hook(_module, _inputs, output):
            hidden, was_tuple = unpack_layer_output(output)
            patched = hidden.clone()
            rep = inj.to(dtype=patched.dtype)
            if alpha >= 1.0:
                patched[:, -1, :] = rep
            else:
                patched[:, -1, :] = (1.0 - alpha) * patched[:, -1, :] + alpha * rep
            return repack_layer_output(output, patched, was_tuple)

        handle = layers[layer_s].register_forward_hook(_inject_hook)
        try:
            out = student_model(**enc, use_cache=False)
        finally:
            handle.remove()

        last_logits = out.logits[:, -1, :].float()
        score_mat = torch.stack([last_logits[:, ids].max(dim=-1).values for ids in opt_ids], dim=-1)
        probs = F.softmax(score_mat, dim=-1).cpu().numpy()
        sorted_scores, _ = torch.sort(score_mat, dim=-1, descending=True)
        margins = (sorted_scores[:, 0] - sorted_scores[:, 1]).cpu().tolist()
        preds = score_mat.argmax(dim=-1).cpu().tolist()

        for b_idx, it in enumerate(batch):
            p_vec = probs[b_idx]
            one_hot = np.zeros(4, dtype=np.float64)
            one_hot[it.answer_idx] = 1.0
            records.append(
                {
                    "qid": it.qid,
                    "benchmark": it.benchmark,
                    "gold": int(it.answer_idx),
                    "pred": int(preds[b_idx]),
                    "gold_prob": round(float(p_vec[it.answer_idx]), 5),
                    "margin": round(float(margins[b_idx]), 4),
                    "brier": round(float(np.mean((p_vec - one_hot) ** 2)), 5),
                    "truncated": False,
                }
            )
    return records


def _score_cross_model_records(
    records: Sequence[dict],
    base_records: Sequence[dict],
    teacher_records: Sequence[dict],
) -> dict:
    """Compute overall accuracy, per-benchmark acc, dark-memory recovery, teacher agreement, bias & McNemar p."""
    overall = summarize_mcq_predictions(records, n_options=4)

    by_bench: dict[str, dict] = {}
    for b_name in sorted({r["benchmark"] for r in records}):
        sub = [r for r in records if r["benchmark"] == b_name]
        by_bench[b_name] = summarize_mcq_predictions(sub, n_options=4)

    w2r = r2w = dm_total = dm_recovered = agree_teacher = 0
    for rec, b_rec, t_rec in zip(records, base_records, teacher_records):
        b_ok = int(b_rec["pred"] == b_rec["gold"])
        t_ok = int(t_rec["pred"] == t_rec["gold"])
        c_ok = int(rec["pred"] == rec["gold"])
        if b_ok == 0 and c_ok == 1:
            w2r += 1
        elif b_ok == 1 and c_ok == 0:
            r2w += 1
        if b_ok == 0 and t_ok == 1:
            dm_total += 1
            dm_recovered += c_ok
        if rec["pred"] == t_rec["pred"]:
            agree_teacher += 1

    return {
        "overall_accuracy": overall["accuracy"],
        "mmlu_professional_medicine": by_bench.get("mmlu_professional_medicine", {}).get("accuracy", 0.0),
        "medqa_usmle": by_bench.get("medqa_usmle", {}).get("accuracy", 0.0),
        "mean_gold_nll": overall["mean_gold_nll"],
        "letter_bias_l_inf": overall["letter_bias_l_inf"],
        "wrong_to_right": w2r,
        "right_to_wrong": r2w,
        "net_flips": w2r - r2w,
        "mcnemar_p": exact_mcnemar_pvalue(w2r, r2w),
        "dark_memory_total": dm_total,
        "dark_memory_recovered": dm_recovered,
        "dark_memory_recovery_rate": dm_recovered / max(1, dm_total),
        "teacher_agreement_rate": agree_teacher / max(1, len(records)),
    }


def run_exp1d_part2_cross_model_plato_sweep(
    *,
    teacher_id: str = DEFAULT_TEACHER_ID,
    student_id: str = DEFAULT_STUDENT_ID,
    output_dir: str | Path = "results/phase1d_cross_plato/part2_cross_model_sweep",
    hf_token: Optional[str] = None,
    teacher_layers: Sequence[int] = (14, 18, 22, 24, 28, 31),
    student_layers: Sequence[int] = (6, 8, 12, 16, 20, 23),
    cal_samples: int = 280,
    last_k_tokens: int = 16,
    pca_dim: int = 256,
    batch_size: int = 8,
    max_length: int = 2048,
    seed: int = 42,
) -> dict:
    """Part 2: Zero-shot cross-model Plato layer sweep from MedGemma-4B (chat) -> Gemma-3-1B (chat) on 572 board Qs."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build 572-Q clinical board eval set (MMLU Prof Med 272 + MedQA-USMLE 300)
    mmlu_prof = load_mmlu_medical(subjects=("professional_medicine",))["mmlu_professional_medicine"]
    medqa_test = load_medqa_usmle(split="test", max_samples=300)
    eval_items = list(mmlu_prof) + list(medqa_test)

    # Strictly disjoint MedQA-train calibration vignettes
    cal_items = load_medqa_usmle(split="train", max_samples=cal_samples)

    # --- Step A: Extract MedGemma-4B (chat) states & free GPU ---
    print(f"[Phase 1D Part 2] Loading teacher {teacher_id} (chat mode)...")
    t_model, t_tok = load_model_and_tokenizer(teacher_id, hf_token=hf_token)
    cal_prompts = [format_mcq_prompt(it, prompt_style="chat", tokenizer=t_tok) for it in cal_items]

    cal_t = _extract_tail_calibration_states(
        t_model, t_tok, cal_prompts, teacher_layers,
        last_k_tokens=last_k_tokens, batch_size=4, max_length=1536,
    )
    eval_t, teacher_recs = _extract_eval_final_states_and_preds(
        t_model, t_tok, eval_items, teacher_layers,
        prompt_style="chat", batch_size=batch_size, max_length=max_length,
    )
    t_summary = summarize_mcq_predictions(teacher_recs, n_options=4)
    print(
        f"[Phase 1D Part 2] Teacher 4B (chat) on {len(eval_items)} Qs: "
        f"acc={t_summary['accuracy']*100:.1f}% (bias={t_summary['letter_bias_l_inf']*100:.1f}%)"
    )

    del t_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- Step B: Extract Gemma-3-1B (chat) states & baseline ---
    print(f"[Phase 1D Part 2] Loading student {student_id} (chat mode)...")
    s_model, s_tok = load_model_and_tokenizer(student_id, hf_token=hf_token)
    device = next(s_model.parameters()).device

    cal_s = _extract_tail_calibration_states(
        s_model, s_tok, cal_prompts, student_layers,
        last_k_tokens=last_k_tokens, batch_size=8, max_length=1536,
    )
    _, base_recs = _extract_eval_final_states_and_preds(
        s_model, s_tok, eval_items, student_layers,
        prompt_style="chat", batch_size=batch_size, max_length=max_length,
    )
    base_metrics = _score_cross_model_records(base_recs, base_recs, teacher_recs)
    print(
        f"[Phase 1D Part 2] Student 1B (chat) baseline: "
        f"overall={base_metrics['overall_accuracy']*100:.1f}% | "
        f"prof_med={base_metrics['mmlu_professional_medicine']*100:.1f}% | "
        f"medqa={base_metrics['medqa_usmle']*100:.1f}% | "
        f"dark_memory_pool={base_metrics['dark_memory_total']} Qs"
    )

    # --- Step C: Sweep (l_T, l_S) Closed-Form Procrustes Injection Grid ---
    grid_rows: list[dict] = []
    acc_mat = np.zeros((len(teacher_layers), len(student_layers)), dtype=np.float64)
    dm_mat = np.zeros((len(teacher_layers), len(student_layers)), dtype=np.float64)

    best_row: Optional[dict] = None
    best_pmap: Optional[ProcrustesMap] = None

    for ti, l_t in enumerate(teacher_layers):
        for si, l_s in enumerate(student_layers):
            pmap = fit_procrustes(cal_t[l_t], cal_s[l_s], pca_dim=pca_dim, scale_mode="norm_match")
            mapped = pmap.transform(eval_t[l_t])
            recs = _evaluate_with_final_token_injection(
                s_model, s_tok, eval_items, l_s, mapped,
                inject_blend=1.0, prompt_style="chat", batch_size=batch_size, max_length=max_length,
            )
            m = _score_cross_model_records(recs, base_recs, teacher_recs)
            acc_mat[ti, si] = m["overall_accuracy"] * 100.0
            dm_mat[ti, si] = m["dark_memory_recovery_rate"] * 100.0

            row = {
                "l_T": int(l_t),
                "l_S": int(l_s),
                "pca_dim": int(pca_dim),
                "cal_mean_cosine": float(pmap.fit_stats["calibration_mean_cosine"]),
                **m,
            }
            grid_rows.append(row)
            print(
                f"  (l_T={l_t:2d} -> l_S={l_s:2d}) | overall={m['overall_accuracy']*100:5.1f}% "
                f"(prof={m['mmlu_professional_medicine']*100:5.1f}%, medqa={m['medqa_usmle']*100:5.1f}%) | "
                f"DM={m['dark_memory_recovery_rate']*100:5.1f}% ({m['dark_memory_recovered']}/{m['dark_memory_total']}) | "
                f"agree4B={m['teacher_agreement_rate']*100:5.1f}% | bias={m['letter_bias_l_inf']*100:4.1f}% | p={m['mcnemar_p']:.4g}"
            )
            if best_row is None or row["overall_accuracy"] > best_row["overall_accuracy"]:
                best_row = row
                best_pmap = pmap

    assert best_row is not None and best_pmap is not None
    best_lt, best_ls = best_row["l_T"], best_row["l_S"]
    print(
        f"\n[Phase 1D Part 2] Best Cross-Model Pair: (l_T={best_lt} -> l_S={best_ls}) "
        f"overall={best_row['overall_accuracy']*100:.1f}% | DM={best_row['dark_memory_recovery_rate']*100:.1f}%"
    )

    # --- Step D: Controls, Rank/Blend Ablation & Stacked Looped-1B Check at (l_T*, l_S*) ---
    controls: dict[str, dict] = {}
    for ctrl_mode in ("random_orthogonal", "unrotated_truncate"):
        cmap = make_control_map(best_pmap, mode=ctrl_mode, seed=seed)
        recs_c = _evaluate_with_final_token_injection(
            s_model, s_tok, eval_items, best_ls, cmap.transform(eval_t[best_lt]),
            inject_blend=1.0, prompt_style="chat", batch_size=batch_size, max_length=max_length,
        )
        controls[ctrl_mode] = _score_cross_model_records(recs_c, base_recs, teacher_recs)

    rank_ablation: dict[str, dict] = {}
    for rank in (128, 256, 512, None):
        r_key = f"pca_{rank}" if rank is not None else "full_rank"
        pmap_r = fit_procrustes(cal_t[best_lt], cal_s[best_ls], pca_dim=rank, scale_mode="norm_match")
        recs_r = _evaluate_with_final_token_injection(
            s_model, s_tok, eval_items, best_ls, pmap_r.transform(eval_t[best_lt]),
            inject_blend=1.0, prompt_style="chat", batch_size=batch_size, max_length=max_length,
        )
        rank_ablation[r_key] = _score_cross_model_records(recs_r, base_recs, teacher_recs)

    blend_ablation: dict[str, dict] = {}
    best_mapped = best_pmap.transform(eval_t[best_lt])
    for b_val in (0.25, 0.50, 0.75, 1.0):
        recs_b = _evaluate_with_final_token_injection(
            s_model, s_tok, eval_items, best_ls, best_mapped,
            inject_blend=b_val, prompt_style="chat", batch_size=batch_size, max_length=max_length,
        )
        blend_ablation[f"blend_{int(round(b_val*100)):03d}"] = _score_cross_model_records(recs_b, base_recs, teacher_recs)

    # Check whether stacking zero-shot Self-Loop (layers 6..14, identity a=0.50 b=0.25) + Cross-Model Plato helps
    ctrl_loop = LoopedGemmaController(
        s_model, loop_start=6, loop_end=14, num_passes=2,
        bridge_mode="identity", reentry_alpha=0.50, gate_mode="fixed", fixed_out_blend=0.25,
    ).to(device).attach()
    recs_stacked = _evaluate_with_final_token_injection(
        s_model, s_tok, eval_items, best_ls, best_mapped,
        inject_blend=1.0, prompt_style="chat", batch_size=batch_size, max_length=max_length,
    )
    ctrl_loop.detach()
    stacked_metrics = _score_cross_model_records(recs_stacked, base_recs, teacher_recs)

    # --- Plot 6x6 Clinical Board Transfer Heatmaps ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0))
    im1 = ax1.imshow(acc_mat, cmap="viridis", aspect="auto")
    ax1.set_title(f"Cross-Model Plato Accuracy (%) on 572 Board Qs\n(1B base={base_metrics['overall_accuracy']*100:.1f}%, 4B={t_summary['accuracy']*100:.1f}%)")
    ax1.set_xticks(range(len(student_layers)), [str(x) for x in student_layers])
    ax1.set_yticks(range(len(teacher_layers)), [str(x) for x in teacher_layers])
    ax1.set_xlabel("Student Layer l_S (Gemma-3-1B chat)")
    ax1.set_ylabel("Teacher Layer l_T (MedGemma-4B chat)")
    for i in range(len(teacher_layers)):
        for j in range(len(student_layers)):
            ax1.text(j, i, f"{acc_mat[i, j]:.1f}", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    fig.colorbar(im1, ax=ax1, fraction=0.046)

    im2 = ax2.imshow(dm_mat, cmap="magma", aspect="auto")
    ax2.set_title(f"Dark-Memory Recovery Rate (%)\n(Pool = {base_metrics['dark_memory_total']} Qs where 1B wrong & 4B right)")
    ax2.set_xticks(range(len(student_layers)), [str(x) for x in student_layers])
    ax2.set_yticks(range(len(teacher_layers)), [str(x) for x in teacher_layers])
    ax2.set_xlabel("Student Layer l_S (Gemma-3-1B chat)")
    ax2.set_ylabel("Teacher Layer l_T (MedGemma-4B chat)")
    for i in range(len(teacher_layers)):
        for j in range(len(student_layers)):
            ax2.text(j, i, f"{dm_mat[i, j]:.1f}", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    fig.colorbar(im2, ax=ax2, fraction=0.046)

    fig.tight_layout()
    fig.savefig(out_dir / "cross_plato_heatmap.png", dpi=150)
    plt.close(fig)

    # Write Markdown report
    top_rows = sorted(grid_rows, key=lambda r: r["overall_accuracy"], reverse=True)[:10]
    md_lines = [
        "# Phase 1D Part 2: Cross-Model Plato's Key Sweep (`MedGemma-4B chat -> Gemma-3-1B chat`)\n",
        f"- **Eval Set:** 572 clinical board vignettes (`mmlu_professional_medicine` 272 + `medqa_usmle` 300)",
        f"- **1B Chat Baseline:** `{base_metrics['overall_accuracy']*100:.1f}%` (Prof Med `{base_metrics['mmlu_professional_medicine']*100:.1f}%`, MedQA `{base_metrics['medqa_usmle']*100:.1f}%`, Bias `{base_metrics['letter_bias_l_inf']*100:.1f}%`)",
        f"- **4B Chat Ceiling:** `{t_summary['accuracy']*100:.1f}%` (Bias `{t_summary['letter_bias_l_inf']*100:.1f}%`) | **Dark-Memory Pool:** `{base_metrics['dark_memory_total']}` Qs\n",
        "## Top 10 `(l_T, l_S)` Pairs (PCA-256, `inject_blend = 1.0`)\n",
        "| Pair `(l_T -> l_S)` | Overall (572Q) | MMLU Prof Med | MedQA-USMLE | Dark-Memory Rec. | 4B Agreement | Letter Bias ↓ | W→R / R→W | McNemar p |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in top_rows:
        md_lines.append(
            f"| `({r['l_T']} -> {r['l_S']})` | **{r['overall_accuracy']*100:.1f}%** | {r['mmlu_professional_medicine']*100:.1f}% | "
            f"{r['medqa_usmle']*100:.1f}% | **{r['dark_memory_recovery_rate']*100:.1f}%** ({r['dark_memory_recovered']}/{r['dark_memory_total']}) | "
            f"{r['teacher_agreement_rate']*100:.1f}% | {r['letter_bias_l_inf']*100:.1f}% | "
            f"+{r['wrong_to_right']} / -{r['right_to_wrong']} | {r['mcnemar_p']:.4g} |"
        )

    md_lines.extend([
        f"\n## Falsification Controls, Rank/Blend Ablation & Loop Stacking at Best Pair `({best_lt} -> {best_ls})`\n",
        "| Variant | Overall (572Q) | MMLU Prof Med | MedQA-USMLE | Dark-Memory Rec. | 4B Agreement | Letter Bias ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    summary_variants = [
        ("best_procrustes_pca256", best_row),
        *[(f"control_{k}", v) for k, v in controls.items()],
        *[(f"rank_{k}", v) for k, v in rank_ablation.items()],
        *[(f"inject_{k}", v) for k, v in blend_ablation.items()],
        ("stacked_loop_plus_cross_plato", stacked_metrics),
    ]
    for name, m in summary_variants:
        md_lines.append(
            f"| `{name}` | **{m['overall_accuracy']*100:.1f}%** | {m['mmlu_professional_medicine']*100:.1f}% | "
            f"{m['medqa_usmle']*100:.1f}% | {m['dark_memory_recovery_rate']*100:.1f}% ({m['dark_memory_recovered']}/{m['dark_memory_total']}) | "
            f"{m['teacher_agreement_rate']*100:.1f}% | {m['letter_bias_l_inf']*100:.1f}% |"
        )

    (out_dir / "cross_plato_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "teacher_id": teacher_id,
        "student_id": student_id,
        "n_eval": len(eval_items),
        "n_cal_prompts": len(cal_prompts),
        "last_k_tokens": int(last_k_tokens),
        "pca_dim": int(pca_dim),
        "teacher_baseline": t_summary,
        "student_baseline": base_metrics,
        "best_pair": best_row,
        "controls": controls,
        "rank_ablation": rank_ablation,
        "blend_ablation": blend_ablation,
        "stacked_loop_plus_cross_plato": stacked_metrics,
        "grid": grid_rows,
    }
    (out_dir / "cross_plato_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    del s_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary
