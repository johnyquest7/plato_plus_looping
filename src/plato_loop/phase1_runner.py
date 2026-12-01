"""Phase 1 Experimental Runner: Zero-Shot Forensics, Bridge Mechanism Ablation & Architecture Grid.

All outputs are lightweight JSON/MD/PNG summaries under results/phase1_forensics/
with zero filesystem paths or identifiable metadata.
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

from plato_loop.loop_controller import (
    BridgeMode,
    LoopedGemmaController,
    fit_self_procrustes_bridge,
)
from plato_loop.med_eval import (
    MedicalMCQ,
    build_comparison_markdown,
    compare_runs_mcnemar,
    evaluate_medical_suite,
    evaluate_permutation_invariance,
    load_fast_medical_benchmarks,
    load_medqa_train_calibration_prompts,
)
from plato_loop.med_probes import (
    MedicalProbe,
    answer_matches_prediction,
    build_1hop_probes,
    build_2hop_probes,
    split_probes_by_subject,
)
from plato_loop.models import DEFAULT_STUDENT_ID, DEFAULT_TEACHER_ID, load_model_and_tokenizer


@torch.no_grad()
def score_probes_accuracy(
    model,
    tokenizer,
    probes: Sequence[MedicalProbe],
    batch_size: int = 16,
) -> dict:
    """Evaluate 1-hop or 2-hop medical probes via greedy next-token prediction."""
    if not probes:
        return {"accuracy": 0.0, "correct": 0, "total": 0}
    device = next(model.parameters()).device
    tokenizer.padding_side = "left"
    correct = 0
    for start in range(0, len(probes), batch_size):
        batch = probes[start : start + batch_size]
        enc = tokenizer([p.prompt for p in batch], return_tensors="pt", padding=True).to(device)
        out = model(**enc, use_cache=False)
        top_ids = out.logits[:, -1, :].argmax(dim=-1).tolist()
        for tid, p in zip(top_ids, batch):
            pred = tokenizer.decode([tid], skip_special_tokens=True)
            correct += int(answer_matches_prediction(pred, p.answer, p.aliases))
    return {
        "accuracy": correct / len(probes),
        "correct": correct,
        "total": len(probes),
    }


def _build_permutation_subset(benchmarks: dict[str, list[MedicalMCQ]]) -> list[MedicalMCQ]:
    """200-question clinical vignette subset for 4-way cyclic option-permutation audit."""
    subset: list[MedicalMCQ] = []
    if "mmlu_professional_medicine" in benchmarks:
        subset.extend(benchmarks["mmlu_professional_medicine"][:120])
    if "medqa_usmle" in benchmarks:
        subset.extend(benchmarks["medqa_usmle"][:80])
    return subset


def run_exp1a_forensics(
    *,
    student_id: str = DEFAULT_STUDENT_ID,
    teacher_id: Optional[str] = DEFAULT_TEACHER_ID,
    output_dir: str | Path = "results/phase1_forensics/exp1a",
    hf_token: Optional[str] = None,
    batch_size: int = 8,
    max_length: int = 2048,
    seed: int = 42,
) -> dict:
    """Exp 1A: Diagnose the zero-shot +6.6 pt MMLU Prof. Med signal, letter bias, chat vs raw, and permutation stability."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    benchmarks = load_fast_medical_benchmarks(medqa_samples=300)
    perm_subset = _build_permutation_subset(benchmarks)

    probes_1h = build_1hop_probes(templates_per_fact=2)
    cal_probes, test_probes_1h = split_probes_by_subject(probes_1h, cal_fraction=0.65, seed=seed)
    probes_2h = build_2hop_probes()

    model, tokenizer = load_model_and_tokenizer(student_id, hf_token=hf_token)
    device = next(model.parameters()).device

    # 1. Base 1B (raw & chat)
    res_base_raw = evaluate_medical_suite(
        "01_base_1b_raw", model, tokenizer, benchmarks,
        output_dir=out_dir, batch_size=batch_size, max_length=max_length, prompt_style="raw",
    )
    res_base_chat = evaluate_medical_suite(
        "02_base_1b_chat", model, tokenizer, benchmarks,
        output_dir=out_dir, batch_size=batch_size, max_length=max_length, prompt_style="chat",
    )
    perm_base = evaluate_permutation_invariance(
        model, tokenizer, perm_subset, batch_size=batch_size, max_length=max_length, prompt_style="raw",
    )
    p1_base = score_probes_accuracy(model, tokenizer, test_probes_1h)
    p2_base = score_probes_accuracy(model, tokenizer, probes_2h)

    # 2. Replicate Self-Procrustes loop (6..14, blend=0.25) with probe-calibrated AND MedQA-train-calibrated bridges
    bridge_probes = fit_self_procrustes_bridge(
        model, tokenizer, [p.prompt for p in cal_probes[:250]],
        loop_start=6, loop_end=14, tokens_per_text=12, max_length=512, seed=seed,
    )
    ctrl_plato_probes = LoopedGemmaController(
        model, loop_start=6, loop_end=14, num_passes=2,
        bridge_mode="procrustes", procrustes_map=bridge_probes,
        reentry_alpha=1.0, gate_mode="fixed", fixed_out_blend=0.25,
    ).to(device).attach()

    res_plato_025 = evaluate_medical_suite(
        "03_loop_plato_probecal_b025_raw", model, tokenizer, benchmarks,
        output_dir=out_dir, batch_size=batch_size, max_length=max_length, prompt_style="raw",
        extra_meta={"bridge_fit_stats": bridge_probes.fit_stats},
    )
    perm_plato = evaluate_permutation_invariance(
        model, tokenizer, perm_subset, batch_size=batch_size, max_length=max_length, prompt_style="raw",
    )
    p1_plato = score_probes_accuracy(model, tokenizer, test_probes_1h)
    p2_plato = score_probes_accuracy(model, tokenizer, probes_2h)
    ctrl_plato_probes.detach()

    # 3. Direct Identity loop (6..14, blend=0.25) control + permutation audit
    ctrl_ident = LoopedGemmaController(
        model, loop_start=6, loop_end=14, num_passes=2,
        bridge_mode="identity", reentry_alpha=1.0, gate_mode="fixed", fixed_out_blend=0.25,
    ).to(device).attach()
    res_ident_025 = evaluate_medical_suite(
        "04_loop_identity_b025_raw", model, tokenizer, benchmarks,
        output_dir=out_dir, batch_size=batch_size, max_length=max_length, prompt_style="raw",
    )
    perm_ident = evaluate_permutation_invariance(
        model, tokenizer, perm_subset, batch_size=batch_size, max_length=max_length, prompt_style="raw",
    )
    p1_ident = score_probes_accuracy(model, tokenizer, test_probes_1h)
    p2_ident = score_probes_accuracy(model, tokenizer, probes_2h)
    ctrl_ident.detach()

    # Free 1B before optionally loading 4B reference
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    teacher_comparisons = {}
    if teacher_id:
        t_model, t_tok = load_model_and_tokenizer(teacher_id, hf_token=hf_token)
        res_4b_raw = evaluate_medical_suite(
            "05_medgemma_4b_raw", t_model, t_tok, benchmarks,
            output_dir=out_dir, batch_size=batch_size, max_length=max_length, prompt_style="raw",
        )
        res_4b_chat = evaluate_medical_suite(
            "06_medgemma_4b_chat", t_model, t_tok, benchmarks,
            output_dir=out_dir, batch_size=batch_size, max_length=max_length, prompt_style="chat",
        )
        teacher_comparisons = {
            "4b_raw_vs_1b_raw": compare_runs_mcnemar(res_base_raw, res_4b_raw),
            "4b_chat_vs_4b_raw": compare_runs_mcnemar(res_4b_raw, res_4b_chat),
        }
        del t_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "student_id": student_id,
        "teacher_id": teacher_id,
        "mcnemar_vs_base_raw": {
            "base_chat": compare_runs_mcnemar(res_base_raw, res_base_chat),
            "plato_probecal_b025": compare_runs_mcnemar(res_base_raw, res_plato_025),
            "identity_b025": compare_runs_mcnemar(res_base_raw, res_ident_025),
            **teacher_comparisons,
        },
        "permutation_audit_200q": {
            "base_1b_raw": perm_base,
            "plato_probecal_b025": perm_plato,
            "identity_b025": perm_ident,
        },
        "probe_accuracy": {
            "base_1b": {"1hop": p1_base, "2hop": p2_base},
            "plato_probecal_b025": {"1hop": p1_plato, "2hop": p2_plato},
            "identity_b025": {"1hop": p1_ident, "2hop": p2_ident},
        },
    }
    (out_dir / "exp1a_forensics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    build_comparison_markdown(
        out_dir,
        baseline_run_name="01_base_1b_raw",
        title="Phase 1A Forensics: Base 1B vs. Looped 1B vs. MedGemma-4B",
        out_filename="exp1a_comparison.md",
    )
    return summary


def run_exp1b_bridge_ablation(
    *,
    student_id: str = DEFAULT_STUDENT_ID,
    output_dir: str | Path = "results/phase1_forensics/exp1b",
    hf_token: Optional[str] = None,
    loop_start: int = 6,
    loop_end: int = 14,
    blends: Sequence[float] = (0.10, 0.20, 0.25, 0.35, 0.50),
    batch_size: int = 8,
    max_length: int = 2048,
    seed: int = 42,
) -> dict:
    """Exp 1B: Controlled ablation of identity vs norm_only vs procrustes_full vs procrustes_pca256."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    benchmarks = load_fast_medical_benchmarks(medqa_samples=300)
    cal_texts = load_medqa_train_calibration_prompts(max_samples=180)
    probes_1h = build_1hop_probes(templates_per_fact=2)
    _, test_probes_1h = split_probes_by_subject(probes_1h, cal_fraction=0.65, seed=seed)
    probes_2h = build_2hop_probes()

    model, tokenizer = load_model_and_tokenizer(student_id, hf_token=hf_token)
    device = next(model.parameters()).device

    res_base = evaluate_medical_suite(
        "00_base_1b", model, tokenizer, benchmarks,
        output_dir=out_dir, batch_size=batch_size, max_length=max_length, prompt_style="raw",
    )
    base_1h = score_probes_accuracy(model, tokenizer, test_probes_1h)
    base_2h = score_probes_accuracy(model, tokenizer, probes_2h)

    # Fit MedQA-train-calibrated full-rank & PCA-256 Self-Procrustes bridges
    bridge_full = fit_self_procrustes_bridge(
        model, tokenizer, cal_texts,
        loop_start=loop_start, loop_end=loop_end, tokens_per_text=32, max_length=1024, pca_dim=None, seed=seed,
    )
    bridge_pca = fit_self_procrustes_bridge(
        model, tokenizer, cal_texts,
        loop_start=loop_start, loop_end=loop_end, tokens_per_text=32, max_length=1024, pca_dim=256, seed=seed,
    )

    bridge_specs: list[tuple[str, BridgeMode, Optional[object]]] = [
        ("identity", "identity", None),
        ("norm_only", "norm_only", None),
        ("procrustes_full", "procrustes", bridge_full),
        ("procrustes_pca256", "procrustes", bridge_pca),
    ]

    grid_rows: list[dict] = []
    for label, b_mode, pmap in bridge_specs:
        for b in blends:
            run_name = f"{label}_b{int(round(b * 100)):03d}"
            ctrl = LoopedGemmaController(
                model,
                loop_start=loop_start,
                loop_end=loop_end,
                num_passes=2,
                bridge_mode=b_mode,
                procrustes_map=pmap,
                reentry_alpha=1.0,
                gate_mode="fixed",
                fixed_out_blend=b,
            ).to(device).attach()

            res = evaluate_medical_suite(
                run_name, model, tokenizer, benchmarks,
                output_dir=out_dir, batch_size=batch_size, max_length=max_length, prompt_style="raw",
                extra_meta={"bridge_label": label, "blend": b, "loop_band": [loop_start, loop_end]},
            )
            p1 = score_probes_accuracy(model, tokenizer, test_probes_1h)
            p2 = score_probes_accuracy(model, tokenizer, probes_2h)
            ctrl.detach()

            cmp = compare_runs_mcnemar(res_base, res)
            grid_rows.append(
                {
                    "run_name": run_name,
                    "bridge": label,
                    "blend": float(b),
                    "macro_avg": res["macro_avg_accuracy"],
                    "macro_delta_pts": cmp["macro_delta_pts"],
                    "mcnemar_p": cmp["overall_mcnemar_p"],
                    "medqa_usmle": res["benchmarks"]["medqa_usmle"]["accuracy"],
                    "mmlu_prof_med": res["benchmarks"]["mmlu_professional_medicine"]["accuracy"],
                    "nll": res["macro_mean_gold_nll"],
                    "letter_bias": res["macro_letter_bias_l_inf"],
                    "probe_1hop": p1["accuracy"],
                    "probe_2hop": p2["accuracy"],
                }
            )

    # Plot Macro Avg vs Blend for all 4 bridge modes
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    ax1.axhline(res_base["macro_avg_accuracy"] * 100, color="black", linestyle="--", linewidth=1.2, label="Base 1-pass")
    ax2.axhline(res_base["benchmarks"]["mmlu_professional_medicine"]["accuracy"] * 100, color="black", linestyle="--", linewidth=1.2, label="Base 1-pass")

    for label, _, _ in bridge_specs:
        sub = [r for r in grid_rows if r["bridge"] == label]
        xs = [r["blend"] for r in sub]
        ax1.plot(xs, [r["macro_avg"] * 100 for r in sub], marker="o", linewidth=1.8, label=label)
        ax2.plot(xs, [r["mmlu_prof_med"] * 100 for r in sub], marker="o", linewidth=1.8, label=label)

    ax1.set_title("Macro Avg (1,010 Medical Qs)")
    ax1.set_xlabel("Exit Blend")
    ax1.set_ylabel("Accuracy (%)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.set_title("MMLU Professional Medicine (272 Qs)")
    ax2.set_xlabel("Exit Blend")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "exp1b_bridge_ablation.png", dpi=150)
    plt.close(fig)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "student_id": student_id,
        "loop_band": [loop_start, loop_end],
        "base_macro_avg": res_base["macro_avg_accuracy"],
        "base_probes": {"1hop": base_1h, "2hop": base_2h},
        "bridge_fit_stats": {
            "procrustes_full": bridge_full.fit_stats,
            "procrustes_pca256": bridge_pca.fit_stats,
        },
        "rows": grid_rows,
    }
    (out_dir / "exp1b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    build_comparison_markdown(
        out_dir,
        baseline_run_name="00_base_1b",
        title="Phase 1B Bridge Mechanism Ablation (Layers 6..14, K=2)",
        out_filename="exp1b_comparison.md",
    )
    return summary


def run_exp1c_architecture_grid(
    *,
    student_id: str = DEFAULT_STUDENT_ID,
    output_dir: str | Path = "results/phase1_forensics/exp1c",
    hf_token: Optional[str] = None,
    bridge_modes: Sequence[BridgeMode] = ("identity", "norm_only", "procrustes"),
    reentry_alphas: Sequence[float] = (0.25, 0.50, 0.75, 1.0),
    num_passes_list: Sequence[int] = (2, 3, 4),
    layer_bands: Sequence[tuple[int, int]] = ((6, 14), (8, 16), (6, 17), (10, 18)),
    default_blend: float = 0.25,
    batch_size: int = 8,
    max_length: int = 2048,
    seed: int = 42,
) -> dict:
    """Exp 1C: Sweep prelude injection (reentry_alpha), loop depth (K=2..4), and layer bands."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    benchmarks = load_fast_medical_benchmarks(medqa_samples=300)
    perm_subset = _build_permutation_subset(benchmarks)
    cal_texts = load_medqa_train_calibration_prompts(max_samples=160)
    probes_2h = build_2hop_probes()

    model, tokenizer = load_model_and_tokenizer(student_id, hf_token=hf_token)
    device = next(model.parameters()).device

    res_base = evaluate_medical_suite(
        "00_base_1b", model, tokenizer, benchmarks,
        output_dir=out_dir, batch_size=batch_size, max_length=max_length, prompt_style="raw",
    )

    # Cache Self-Procrustes bridges per band so each band is calibrated only once
    band_bridges = {}
    if "procrustes" in bridge_modes:
        for ls, le in layer_bands:
            band_bridges[(ls, le)] = fit_self_procrustes_bridge(
                model, tokenizer, cal_texts,
                loop_start=ls, loop_end=le, tokens_per_text=32, max_length=1024, seed=seed,
            )

    all_rows: list[dict] = []

    # Part 1: Sweep reentry_alpha at default band (6, 14), K=2
    for b_mode in bridge_modes:
        pmap = band_bridges.get((6, 14)) if b_mode == "procrustes" else None
        for alpha in reentry_alphas:
            run_name = f"alpha_{b_mode}_a{int(round(alpha * 100)):03d}_k2"
            ctrl = LoopedGemmaController(
                model, loop_start=6, loop_end=14, num_passes=2,
                bridge_mode=b_mode, procrustes_map=pmap,
                reentry_alpha=alpha, gate_mode="fixed", fixed_out_blend=default_blend,
            ).to(device).attach()
            res = evaluate_medical_suite(
                run_name, model, tokenizer, benchmarks,
                output_dir=out_dir, batch_size=batch_size, max_length=max_length, prompt_style="raw",
                extra_meta={"sweep": "reentry_alpha", "bridge_mode": b_mode, "reentry_alpha": alpha, "K": 2, "band": [6, 14]},
            )
            p2 = score_probes_accuracy(model, tokenizer, probes_2h)
            ctrl.detach()
            cmp = compare_runs_mcnemar(res_base, res)
            all_rows.append(
                {
                    "run_name": run_name,
                    "sweep": "reentry_alpha",
                    "bridge_mode": b_mode,
                    "reentry_alpha": float(alpha),
                    "K": 2,
                    "band": [6, 14],
                    "macro_avg": res["macro_avg_accuracy"],
                    "macro_delta_pts": cmp["macro_delta_pts"],
                    "mcnemar_p": cmp["overall_mcnemar_p"],
                    "nll": res["macro_mean_gold_nll"],
                    "letter_bias": res["macro_letter_bias_l_inf"],
                    "probe_2hop": p2["accuracy"],
                }
            )

    # Pick best reentry_alpha per bridge_mode for Part 2 (K sweep) & Part 3 (band sweep)
    best_alpha_by_mode: dict[str, float] = {}
    for b_mode in bridge_modes:
        sub = [r for r in all_rows if r["sweep"] == "reentry_alpha" and r["bridge_mode"] == b_mode]
        best_alpha_by_mode[b_mode] = max(sub, key=lambda r: r["macro_avg"])["reentry_alpha"]

    # Part 2: Loop depth K = 2, 3, 4 at (6, 14) with best alpha
    for b_mode in bridge_modes:
        pmap = band_bridges.get((6, 14)) if b_mode == "procrustes" else None
        alpha = best_alpha_by_mode[b_mode]
        for k_pass in num_passes_list:
            if k_pass == 2:
                continue  # Already evaluated in Part 1
            run_name = f"depth_{b_mode}_a{int(round(alpha * 100)):03d}_k{k_pass}"
            ctrl = LoopedGemmaController(
                model, loop_start=6, loop_end=14, num_passes=k_pass, max_passes=max(num_passes_list),
                bridge_mode=b_mode, procrustes_map=pmap,
                reentry_alpha=alpha, gate_mode="fixed", fixed_out_blend=default_blend,
            ).to(device).attach()
            res = evaluate_medical_suite(
                run_name, model, tokenizer, benchmarks,
                output_dir=out_dir, batch_size=batch_size, max_length=max_length, prompt_style="raw",
                extra_meta={"sweep": "num_passes", "bridge_mode": b_mode, "reentry_alpha": alpha, "K": k_pass, "band": [6, 14]},
            )
            p2 = score_probes_accuracy(model, tokenizer, probes_2h)
            ctrl.detach()
            cmp = compare_runs_mcnemar(res_base, res)
            all_rows.append(
                {
                    "run_name": run_name,
                    "sweep": "num_passes",
                    "bridge_mode": b_mode,
                    "reentry_alpha": float(alpha),
                    "K": int(k_pass),
                    "band": [6, 14],
                    "macro_avg": res["macro_avg_accuracy"],
                    "macro_delta_pts": cmp["macro_delta_pts"],
                    "mcnemar_p": cmp["overall_mcnemar_p"],
                    "nll": res["macro_mean_gold_nll"],
                    "letter_bias": res["macro_letter_bias_l_inf"],
                    "probe_2hop": p2["accuracy"],
                }
            )

    # Part 3: Layer bands at K=2 with best alpha
    for b_mode in bridge_modes:
        alpha = best_alpha_by_mode[b_mode]
        for ls, le in layer_bands:
            if (ls, le) == (6, 14):
                continue
            pmap = band_bridges.get((ls, le)) if b_mode == "procrustes" else None
            run_name = f"band_{b_mode}_l{ls}to{le}_a{int(round(alpha * 100)):03d}_k2"
            ctrl = LoopedGemmaController(
                model, loop_start=ls, loop_end=le, num_passes=2,
                bridge_mode=b_mode, procrustes_map=pmap,
                reentry_alpha=alpha, gate_mode="fixed", fixed_out_blend=default_blend,
            ).to(device).attach()
            res = evaluate_medical_suite(
                run_name, model, tokenizer, benchmarks,
                output_dir=out_dir, batch_size=batch_size, max_length=max_length, prompt_style="raw",
                extra_meta={"sweep": "layer_band", "bridge_mode": b_mode, "reentry_alpha": alpha, "K": 2, "band": [ls, le]},
            )
            p2 = score_probes_accuracy(model, tokenizer, probes_2h)
            ctrl.detach()
            cmp = compare_runs_mcnemar(res_base, res)
            all_rows.append(
                {
                    "run_name": run_name,
                    "sweep": "layer_band",
                    "bridge_mode": b_mode,
                    "reentry_alpha": float(alpha),
                    "K": 2,
                    "band": [ls, le],
                    "macro_avg": res["macro_avg_accuracy"],
                    "macro_delta_pts": cmp["macro_delta_pts"],
                    "mcnemar_p": cmp["overall_mcnemar_p"],
                    "nll": res["macro_mean_gold_nll"],
                    "letter_bias": res["macro_letter_bias_l_inf"],
                    "probe_2hop": p2["accuracy"],
                }
            )

    # Permutation audit on overall Phase 1C winner
    winner = max(all_rows, key=lambda r: r["macro_avg"])
    w_ls, w_le = winner["band"]
    w_pmap = band_bridges.get((w_ls, w_le)) if winner["bridge_mode"] == "procrustes" else None
    ctrl_win = LoopedGemmaController(
        model, loop_start=w_ls, loop_end=w_le, num_passes=winner["K"], max_passes=max(4, winner["K"]),
        bridge_mode=winner["bridge_mode"], procrustes_map=w_pmap,
        reentry_alpha=winner["reentry_alpha"], gate_mode="fixed", fixed_out_blend=default_blend,
    ).to(device).attach()
    perm_winner = evaluate_permutation_invariance(
        model, tokenizer, perm_subset, batch_size=batch_size, max_length=max_length, prompt_style="raw",
    )
    ctrl_win.detach()

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "student_id": student_id,
        "base_macro_avg": res_base["macro_avg_accuracy"],
        "best_alpha_by_mode": best_alpha_by_mode,
        "winner": winner,
        "winner_permutation_audit_200q": perm_winner,
        "rows": all_rows,
    }
    (out_dir / "exp1c_grid_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    build_comparison_markdown(
        out_dir,
        baseline_run_name="00_base_1b",
        title="Phase 1C Loop Architecture Grid (Reentry Alpha, Depth K, Layer Bands)",
        out_filename="exp1c_comparison.md",
    )
    return summary
