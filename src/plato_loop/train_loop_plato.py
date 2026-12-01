"""Phase 2 & 3 Controlled Trainer: Looped Gemma-3-1B + Cross-Model Plato's Key (MedGemma-4B l_T=24,28 -> l_S=16).

Implements the 5-model controlled comparison on identical balanced MedQA-train (chat) data and LoRA budget:
- M1_1pass_sft           : Standard 1-pass LoRA SFT (non-looped baseline)
- M2_loop_sft            : Looped layers 8..16 x2 (reentry_alpha=0.50, pass embeddings, warm sigmoid gate, no teacher)
- M3_1pass_plato         : 1-pass LoRA SFT + Cross-Model Plato (l_T=28 -> l_S=16, pca_dim=128)
- M4_loop_plato_pass2    : Looped layers 8..16 x2 + Cross-Model Plato (28 -> 16) on Pass 2 ONLY
- M5_loop_plato_dual     : Looped layers 8..16 x2 + Dual-Depth Plato (Pass 1 <- l_T=24, Pass 2 <- l_T=28)

Also supports:
- Optional Pass-2-only LoRA mode (M2b / M4b) where Pass 1 runs frozen base weights
- Full standalone 1B evaluation (zero MedGemma at inference): Fast Suite (1,010 Qs), Dark-Memory Recovery,
  200-Q 4-way cyclic permutation audit, test-time depth scaling (K=1..4), and Full Gate Suite (2,862 Qs).
"""

from __future__ import annotations

import gc
import inspect
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from tqdm import tqdm

from plato_loop.loop_controller import BridgeMode, LoopedGemmaController
from plato_loop.med_eval import (
    MedicalMCQ,
    build_comparison_markdown,
    compare_runs_mcnemar,
    evaluate_medical_suite,
    evaluate_permutation_invariance,
    exact_mcnemar_pvalue,
    load_fast_medical_benchmarks,
    load_full_medical_benchmarks,
)
from plato_loop.models import (
    DEFAULT_STUDENT_ID,
    capture_layers_context,
    disable_broken_torchao_in_peft,
    load_model_and_tokenizer,
)
from plato_loop.procrustes import ProcrustesDistillationLoss, ProcrustesMap

TrainMode = Literal[
    "1pass_sft",
    "loop_sft",
    "1pass_plato",
    "loop_plato_pass2",
    "loop_plato_dual",
]


def _build_tail_token_weights(last_k_tokens: int, final_token_weight: float = 4.0) -> torch.Tensor:
    """Upweight the final decision token (Answer:) relative to preceding tail tokens."""
    w = torch.ones((1, last_k_tokens), dtype=torch.float32)
    w[0, -1] = float(final_token_weight)
    return w


def compute_mcq_loss(
    last_logits: torch.Tensor,
    option_token_ids: Sequence[Sequence[int]],
    gold_idx: torch.Tensor,
    gold_tok: torch.Tensor,
    vocab_ce_weight: float = 0.20,
) -> tuple[torch.Tensor, float]:
    """Combined 4-way option CE + light full-vocab CE to keep A/B/C/D calibrated & on-manifold."""
    logits_f32 = last_logits.float()  # (B, V)
    scores = [logits_f32[:, ids].max(dim=-1).values for ids in option_token_ids]
    score_mat = torch.stack(scores, dim=-1)  # (B, 4)

    loss_opt = F.cross_entropy(score_mat, gold_idx)
    loss_voc = F.cross_entropy(logits_f32, gold_tok)
    total = loss_opt + float(vocab_ce_weight) * loss_voc
    acc = float((score_mat.argmax(dim=-1) == gold_idx).float().mean().item())
    return total, acc


def train_medical_loop_plato(
    run_name: str,
    mode: TrainMode,
    cache_dir: str | Path,
    checkpoint_dir: str | Path,
    results_dir: str | Path,
    *,
    student_id: str = DEFAULT_STUDENT_ID,
    loop_start: int = 8,
    loop_end: int = 16,
    num_passes: int = 2,
    bridge_mode: BridgeMode = "identity",
    reentry_alpha: float = 0.50,
    init_gate_prob: float = 0.50,
    use_pass_embeddings: bool = True,
    pass2_only_adapter: bool = False,
    epochs: int = 2,
    batch_size: int = 4,
    grad_accum_steps: int = 2,
    lr: float = 1.5e-4,
    ctrl_lr: float = 3e-3,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lambda_plato: float = 0.50,
    dual_pass1_weight: float = 0.35,
    only_align_teacher_correct: bool = True,
    final_token_weight: float = 4.0,
    vocab_ce_weight: float = 0.20,
    max_train_samples: Optional[int] = None,
    hf_token: Optional[str] = None,
    seed: int = 42,
) -> dict:
    """Train one controlled model (M1..M5) on the cached MedQA-train dataset and save sanitized metrics."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        gc.collect()
        torch.cuda.empty_cache()

    cdir = Path(cache_dir)
    ckpt_path = Path(checkpoint_dir) / run_name
    ckpt_path.mkdir(parents=True, exist_ok=True)
    res_path = Path(results_dir) / run_name
    res_path.mkdir(parents=True, exist_ok=True)

    cache = torch.load(cdir / "medqa_plato_cache.pt", map_location="cpu", weights_only=False)
    all_ids: list[torch.Tensor] = cache["input_ids"]
    gold_idx_all: torch.Tensor = cache["gold_idx"]
    gold_tok_all: torch.Tensor = cache["gold_tok"]
    teacher_correct_all: torch.Tensor = cache["teacher_correct"]
    teacher_pca_states: dict[int, torch.Tensor] = cache["teacher_pca_states"]
    opt_ids: list[list[int]] = cache["option_token_ids"]
    last_k: int = int(cache["last_k_tokens"])
    pca_dim: int = int(cache["pca_dim"])
    student_layer: int = int(cache["student_layer"])

    n_samples = len(all_ids) if max_train_samples is None else min(len(all_ids), max_train_samples)
    is_looped = mode in ("loop_sft", "loop_plato_pass2", "loop_plato_dual")
    uses_plato = mode in ("1pass_plato", "loop_plato_pass2", "loop_plato_dual")

    print(
        f"[Train:{run_name}] mode={mode} | n={n_samples} | epochs={epochs} | "
        f"looped={is_looped} ({loop_start}..{loop_end} x{num_passes}) | plato={uses_plato}"
    )

    model, tokenizer = load_model_and_tokenizer(student_id, hf_token=hf_token)
    device = next(model.parameters()).device
    # Gradient checkpointing must stay OFF for hook-based K-pass looping
    model.config.use_cache = False

    # Configure LoRA (if pass2_only_adapter, restrict LoRA strictly to recurrent block layers)
    lora_kwargs: dict = dict(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    if is_looped and pass2_only_adapter:
        lora_kwargs["layers_to_transform"] = list(range(loop_start, loop_end + 1))

    disable_broken_torchao_in_peft()
    model = get_peft_model(model, LoraConfig(**lora_kwargs))
    model.print_trainable_parameters()
    model.train()

    controller: Optional[LoopedGemmaController] = None
    if is_looped:
        controller = LoopedGemmaController(
            model,
            loop_start=loop_start,
            loop_end=loop_end,
            num_passes=num_passes,
            max_passes=4,
            bridge_mode=bridge_mode,
            reentry_alpha=reentry_alpha,
            gate_mode="sigmoid",
            init_gate_prob=init_gate_prob,
            use_pass_embeddings=use_pass_embeddings,
            pass2_only_adapter=pass2_only_adapter,
            record_layer_idx=student_layer,
        ).to(device).attach()

    # Load frozen closed-form Cross-Model Procrustes losses when needed
    plato_loss_28: Optional[ProcrustesDistillationLoss] = None
    plato_loss_24: Optional[ProcrustesDistillationLoss] = None
    tail_weights = _build_tail_token_weights(last_k, final_token_weight=final_token_weight).to(device)

    if uses_plato:
        pmap28 = ProcrustesMap.load(cdir / f"procrustes_t28_s{student_layer}_pca{pca_dim}")
        plato_loss_28 = ProcrustesDistillationLoss(pmap28, use_pca_inputs=True, cosine_weight=0.25).to(device)
        if mode == "loop_plato_dual":
            pmap24 = ProcrustesMap.load(cdir / f"procrustes_t24_s{student_layer}_pca{pca_dim}")
            plato_loss_24 = ProcrustesDistillationLoss(pmap24, use_pca_inputs=True, cosine_weight=0.25).to(device)

    lora_params = [p for p in model.parameters() if p.requires_grad]
    lora_ids = {id(p) for p in lora_params}
    param_groups: list[dict] = [{"params": lora_params, "lr": lr, "weight_decay": 0.01}]
    ctrl_params: list[nn.Parameter] = []
    if controller is not None:
        ctrl_params = [p for p in controller.own_parameters() if id(p) not in lora_ids]
        if ctrl_params:
            param_groups.append({"params": ctrl_params, "lr": ctrl_lr, "weight_decay": 0.0})

    optimizer = torch.optim.AdamW(param_groups)
    eff_batch = max(1, int(batch_size) * int(grad_accum_steps))
    total_opt_steps = max(1, math.ceil((n_samples * epochs) / eff_batch))
    warmup_steps = max(1, int(0.08 * total_opt_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    # Only compute lm_head on the final Answer: token (saves ~6-8 GB VRAM on 262k Gemma-3 vocab!)
    base_fwd_params = inspect.signature(model.get_base_model().forward).parameters
    lm_head_kw: dict = {}
    if "logits_to_keep" in base_fwd_params:
        lm_head_kw["logits_to_keep"] = 1
    elif "num_logits_to_keep" in base_fwd_params:
        lm_head_kw["num_logits_to_keep"] = 1

    history: list[dict] = []
    opt_step = 0
    accum_ce = 0.0
    accum_plato = 0.0
    accum_acc = 0.0
    micro_count = 0
    indices = list(range(n_samples))
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(epochs):
        random.shuffle(indices)
        batch_starts = list(range(0, n_samples, batch_size))
        pbar = tqdm(batch_starts, desc=f"[{run_name}] Epoch {epoch + 1}/{epochs}")
        for b_start in pbar:
            b_idx_list = indices[b_start : b_start + batch_size]
            seqs = [all_ids[i] for i in b_idx_list]
            max_t = max(int(s.shape[0]) for s in seqs)

            # Left-pad mini-batch so final token (-1) and last_k tail tokens align 1-to-1 across batch
            padded_ids = torch.full((len(seqs), max_t), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((len(seqs), max_t), dtype=torch.long)
            for r_i, s in enumerate(seqs):
                slen = int(s.shape[0])
                padded_ids[r_i, max_t - slen :] = s.long()
                attn_mask[r_i, max_t - slen :] = 1

            inp = padded_ids.to(device)
            mask = attn_mask.to(device)
            idx_t = torch.tensor(b_idx_list, dtype=torch.long)
            g_idx = gold_idx_all[idx_t].to(device)
            g_tok = gold_tok_all[idx_t].to(device)
            t_ok_mask = teacher_correct_all[idx_t].to(device)  # (B,) bool

            if mode == "1pass_plato":
                store: dict[int, torch.Tensor] = {}
                with capture_layers_context(model, [student_layer], store, detach=False, to_cpu=False):
                    out = model(input_ids=inp, attention_mask=mask, use_cache=False, **lm_head_kw)
                h_s16_p1 = store[student_layer]
            else:
                out = model(input_ids=inp, attention_mask=mask, use_cache=False, **lm_head_kw)
                h_s16_p1 = None

            loss_ce, acc_item = compute_mcq_loss(
                out.logits[:, -1, :], opt_ids, g_idx, g_tok, vocab_ce_weight=vocab_ce_weight
            )

            loss_plato_val = torch.tensor(0.0, device=device)
            active_plato = uses_plato and (bool(t_ok_mask.any().item()) or not only_align_teacher_correct)

            if active_plato:
                k_eff = min(last_k, max_t)
                w_eff = tail_weights[:, -k_eff:].expand(len(seqs), -1)  # (B, k_eff)
                sample_mask = t_ok_mask.unsqueeze(1).expand(-1, k_eff) if only_align_teacher_correct else None
                t28_target = teacher_pca_states[28][idx_t, -k_eff:, :].to(device)

                if mode == "1pass_plato":
                    assert plato_loss_28 is not None and h_s16_p1 is not None
                    loss_plato_val = plato_loss_28(
                        h_s16_p1[:, -k_eff:, :], t28_target, mask=sample_mask, token_weights=w_eff
                    )
                elif mode == "loop_plato_pass2":
                    assert plato_loss_28 is not None and controller is not None
                    h_p2 = controller.recorded_exit_states[num_passes - 1]
                    loss_plato_val = plato_loss_28(
                        h_p2[:, -k_eff:, :], t28_target, mask=sample_mask, token_weights=w_eff
                    )
                elif mode == "loop_plato_dual":
                    assert plato_loss_28 is not None and plato_loss_24 is not None and controller is not None
                    t24_target = teacher_pca_states[24][idx_t, -k_eff:, :].to(device)
                    h_p1 = controller.recorded_exit_states[0]
                    h_p2 = controller.recorded_exit_states[num_passes - 1]
                    lp1 = plato_loss_24(
                        h_p1[:, -k_eff:, :], t24_target, mask=sample_mask, token_weights=w_eff
                    )
                    lp2 = plato_loss_28(
                        h_p2[:, -k_eff:, :], t28_target, mask=sample_mask, token_weights=w_eff
                    )
                    loss_plato_val = dual_pass1_weight * lp1 + (1.0 - dual_pass1_weight) * lp2

            loss_total = loss_ce + (float(lambda_plato) * loss_plato_val if active_plato else 0.0)
            if not torch.isfinite(loss_total):
                raise RuntimeError(f"Non-finite loss in {run_name} at epoch={epoch+1}, batch={b_start}")

            (loss_total / grad_accum_steps).backward()
            if controller is not None:
                controller.clear_recorded_states()
            accum_ce += float(loss_ce.item())
            accum_plato += float(loss_plato_val.item())
            accum_acc += acc_item
            micro_count += 1
            del out, loss_total, loss_ce, loss_plato_val, h_s16_p1

            if micro_count == grad_accum_steps:
                torch.nn.utils.clip_grad_norm_(lora_params + ctrl_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                entry = {
                    "step": opt_step,
                    "epoch": epoch + 1,
                    "lr": float(scheduler.get_last_lr()[0]),
                    "loss_ce": accum_ce / micro_count,
                    "loss_plato": accum_plato / micro_count,
                    "train_acc": accum_acc / micro_count,
                }
                if controller is not None:
                    entry.update(controller.gate_stats())
                history.append(entry)
                pbar.set_postfix(
                    ce=f"{entry['loss_ce']:.3f}",
                    plato=f"{entry['loss_plato']:.3f}",
                    acc=f"{entry['train_acc']*100:.0f}%",
                    gate=f"{entry.get('mean_signed_gate', 0.0):.2f}",
                )
                accum_ce = accum_plato = accum_acc = 0.0
                micro_count = 0

    if micro_count > 0:
        torch.nn.utils.clip_grad_norm_(lora_params + ctrl_params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        opt_step += 1
        entry = {
            "step": opt_step,
            "epoch": epochs,
            "lr": float(scheduler.get_last_lr()[0]),
            "loss_ce": accum_ce / micro_count,
            "loss_plato": accum_plato / micro_count,
            "train_acc": accum_acc / micro_count,
        }
        if controller is not None:
            entry.update(controller.gate_stats())
        history.append(entry)

    # Save LoRA adapter + optional controller in ephemeral checkpoint_dir (never committed)
    model.save_pretrained(ckpt_path)
    tokenizer.save_pretrained(ckpt_path)
    if controller is not None:
        controller.save_controller(ckpt_path)
        controller.detach()

    # Plot clean training curves into lightweight results/
    if history:
        steps = [h["step"] for h in history]
        n_panels = 3 if is_looped else 2
        fig, axes = plt.subplots(n_panels, 1, figsize=(8.5, 2.8 * n_panels), sharex=True)
        axes[0].plot(steps, [h["loss_ce"] for h in history], label="MCQ CE Loss", linewidth=1.6)
        axes[0].set_ylabel("CE Loss")
        axes[0].set_title(f"{run_name} ({mode})")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(steps, [h["loss_plato"] for h in history], label="Cross-Model Plato Loss", color="tab:purple", linewidth=1.6)
        axes[1].set_ylabel("Plato Loss")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        if is_looped:
            axes[2].plot(steps, [h.get("mean_signed_gate", 0.0) for h in history], label="mean sigmoid(gate)", color="tab:green")
            axes[2].plot(steps, [h.get("max_abs_gate", 0.0) for h in history], label="max sigmoid(gate)", color="tab:orange", alpha=0.75)
            axes[2].set_ylabel("Loop Gate")
            axes[2].set_xlabel("Optimizer Step")
            axes[2].legend()
            axes[2].grid(True, alpha=0.3)
        else:
            axes[1].set_xlabel("Optimizer Step")

        fig.tight_layout()
        fig.savefig(res_path / "training_curves.png", dpi=150)
        plt.close(fig)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "mode": mode,
        "student_id": student_id,
        "is_looped": is_looped,
        "loop_band": [loop_start, loop_end] if is_looped else None,
        "num_passes": num_passes if is_looped else 1,
        "bridge_mode": bridge_mode if is_looped else None,
        "reentry_alpha": reentry_alpha if is_looped else None,
        "pass2_only_adapter": pass2_only_adapter if is_looped else False,
        "lambda_plato": lambda_plato if uses_plato else 0.0,
        "n_train_samples": n_samples,
        "epochs": epochs,
        "final_metrics": history[-1] if history else {},
        "history": history,
    }
    (res_path / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Train:{run_name}] Done. Final: {summary['final_metrics']}")

    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def _compute_dark_memory_from_suite(
    cand_result: dict,
    base_chat_result: dict,
    teacher_chat_result: dict,
) -> dict:
    """Compute Dark-Memory Recovery (base-1B-chat wrong & 4B-chat right) from saved suite predictions."""
    dm_total = dm_recovered = agree_4b = total = 0
    for b_name in ("mmlu_professional_medicine", "medqa_usmle"):
        if b_name not in cand_result["benchmarks"]:
            continue
        c_map = {r["qid"]: r for r in cand_result["benchmarks"][b_name].get("predictions", [])}
        b_map = {r["qid"]: r for r in base_chat_result["benchmarks"][b_name].get("predictions", [])}
        t_map = {r["qid"]: r for r in teacher_chat_result["benchmarks"][b_name].get("predictions", [])}
        for qid, c_rec in c_map.items():
            if qid not in b_map or qid not in t_map:
                continue
            b_rec = b_map[qid]
            t_rec = t_map[qid]
            total += 1
            if c_rec["pred"] == t_rec["pred"]:
                agree_4b += 1
            b_ok = int(b_rec["pred"] == b_rec["gold"])
            t_ok = int(t_rec["pred"] == t_rec["gold"])
            c_ok = int(c_rec["pred"] == c_rec["gold"])
            if b_ok == 0 and t_ok == 1:
                dm_total += 1
                dm_recovered += c_ok
    return {
        "dark_memory_total": dm_total,
        "dark_memory_recovered": dm_recovered,
        "dark_memory_recovery_rate": dm_recovered / max(1, dm_total),
        "teacher_agreement_rate": agree_4b / max(1, total),
    }


def evaluate_trained_checkpoint(
    run_name: str,
    checkpoint_dir: str | Path,
    results_dir: str | Path,
    *,
    student_id: str = DEFAULT_STUDENT_ID,
    benchmarks: Optional[dict[str, list[MedicalMCQ]]] = None,
    base_chat_ref_json: Optional[str | Path] = None,
    teacher_chat_ref_json: Optional[str | Path] = None,
    run_permutation_audit: bool = True,
    test_time_k_list: Sequence[int] = (1, 2, 3, 4),
    batch_size: int = 8,
    max_length: int = 2048,
    hf_token: Optional[str] = None,
) -> dict:
    """Evaluate a standalone trained 1B checkpoint (zero MedGemma!) with forensics, permutation audit & K=1..4 scaling."""
    ckpt_path = Path(checkpoint_dir) / run_name
    eval_dir = Path(results_dir) / "eval_fast"
    eval_dir.mkdir(parents=True, exist_ok=True)

    if benchmarks is None:
        benchmarks = load_fast_medical_benchmarks(medqa_samples=300)

    base_model, tokenizer = load_model_and_tokenizer(student_id, hf_token=hf_token)
    disable_broken_torchao_in_peft()
    model = PeftModel.from_pretrained(base_model, str(ckpt_path))
    model.eval()
    device = next(model.parameters()).device

    controller: Optional[LoopedGemmaController] = None
    if (ckpt_path / "loop_controller.pt").exists():
        controller = LoopedGemmaController.load_onto_model(model, ckpt_path, device=device)
        print(f"[Eval:{run_name}] Loaded loop controller: K={controller.num_passes}, gate={controller.gate_stats()}")

    # 1. Primary evaluation (Fast Dev Suite, 1,010 Qs, chat format)
    extra_meta = {"gate_stats": controller.gate_stats()} if controller is not None else {}
    res_main = evaluate_medical_suite(
        run_name, model, tokenizer, benchmarks,
        output_dir=eval_dir, batch_size=batch_size, max_length=max_length,
        prompt_style="chat", extra_meta=extra_meta, save_predictions=True,
    )

    # 2. 200-Q 4-way cyclic permutation audit
    perm_audit = {}
    if run_permutation_audit:
        perm_subset = list(benchmarks["mmlu_professional_medicine"][:120]) + list(benchmarks["medqa_usmle"][:80])
        perm_audit = evaluate_permutation_invariance(
            model, tokenizer, perm_subset,
            batch_size=batch_size, max_length=max_length, prompt_style="chat",
        )
        print(
            f"[Perm200:{run_name}] shift0={perm_audit['shift0_accuracy']*100:.1f}% | "
            f"perm_mean={perm_audit['permutation_mean_accuracy']*100:.1f}% | "
            f"maj={perm_audit['majority_vote_accuracy']*100:.1f}% | "
            f"consist={perm_audit['full_consistency_rate']*100:.1f}%"
        )

    # 3. Test-time compute scaling (K = 1, 2, 3, 4) for looped checkpoints
    depth_scaling: dict[str, dict] = {}
    if controller is not None:
        orig_k = controller.num_passes
        for k in test_time_k_list:
            if k == orig_k:
                depth_scaling[f"K={k}"] = {
                    "macro_avg": res_main["macro_avg_accuracy"],
                    "medqa_usmle": res_main["benchmarks"]["medqa_usmle"]["accuracy"],
                    "mmlu_professional_medicine": res_main["benchmarks"]["mmlu_professional_medicine"]["accuracy"],
                    "nll": res_main["macro_mean_gold_nll"],
                    "letter_bias": res_main["macro_letter_bias_l_inf"],
                }
                continue
            controller.set_num_passes(k)
            r_k = evaluate_medical_suite(
                f"{run_name}_K{k}", model, tokenizer, benchmarks,
                output_dir=eval_dir / "depth_scaling", batch_size=batch_size, max_length=max_length,
                prompt_style="chat", save_predictions=False,
            )
            depth_scaling[f"K={k}"] = {
                "macro_avg": r_k["macro_avg_accuracy"],
                "medqa_usmle": r_k["benchmarks"]["medqa_usmle"]["accuracy"],
                "mmlu_professional_medicine": r_k["benchmarks"]["mmlu_professional_medicine"]["accuracy"],
                "nll": r_k["macro_mean_gold_nll"],
                "letter_bias": r_k["macro_letter_bias_l_inf"],
            }
        controller.set_num_passes(orig_k)
        controller.detach()

    # 4. Dark-memory recovery vs Phase 1A saved base/teacher chat predictions if provided
    dm_stats = {}
    if base_chat_ref_json and teacher_chat_ref_json:
        bp = Path(base_chat_ref_json)
        tp = Path(teacher_chat_ref_json)
        if bp.exists() and tp.exists():
            dm_stats = _compute_dark_memory_from_suite(
                res_main,
                json.loads(bp.read_text(encoding="utf-8")),
                json.loads(tp.read_text(encoding="utf-8")),
            )
            print(
                f"[DarkMemory:{run_name}] Recovered {dm_stats['dark_memory_recovered']}/{dm_stats['dark_memory_total']} "
                f"({dm_stats['dark_memory_recovery_rate']*100:.1f}%) | 4B agree={dm_stats['teacher_agreement_rate']*100:.1f}%"
            )

    bundle = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "macro_avg_accuracy": res_main["macro_avg_accuracy"],
        "macro_mean_gold_nll": res_main["macro_mean_gold_nll"],
        "macro_letter_bias_l_inf": res_main["macro_letter_bias_l_inf"],
        "per_benchmark": {k: v["accuracy"] for k, v in res_main["benchmarks"].items()},
        "gate_stats": extra_meta.get("gate_stats"),
        "permutation_audit_200q": perm_audit,
        "depth_scaling": depth_scaling,
        "dark_memory": dm_stats,
    }
    (eval_dir / f"summary_{run_name}.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    del model, base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return bundle


def evaluate_full_gate_suite(
    run_names: Sequence[str],
    checkpoint_dir: str | Path,
    results_dir: str | Path,
    *,
    student_id: str = DEFAULT_STUDENT_ID,
    batch_size: int = 8,
    max_length: int = 2048,
    hf_token: Optional[str] = None,
) -> str:
    """Evaluate selected winning checkpoints + base 1B on the Full Gate Suite (2,862 Qs)."""
    out_dir = Path(results_dir) / "eval_full_gate"
    out_dir.mkdir(parents=True, exist_ok=True)
    full_bench = load_full_medical_benchmarks()

    # Base 1B chat floor
    base_model, tokenizer = load_model_and_tokenizer(student_id, hf_token=hf_token)
    evaluate_medical_suite(
        "00_base_1b_chat", base_model, tokenizer, full_bench,
        output_dir=out_dir, batch_size=batch_size, max_length=max_length, prompt_style="chat",
    )
    del base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for run_name in run_names:
        ckpt_path = Path(checkpoint_dir) / run_name
        base_model, tokenizer = load_model_and_tokenizer(student_id, hf_token=hf_token)
        disable_broken_torchao_in_peft()
        model = PeftModel.from_pretrained(base_model, str(ckpt_path))
        model.eval()
        device = next(model.parameters()).device

        controller = None
        if (ckpt_path / "loop_controller.pt").exists():
            controller = LoopedGemmaController.load_onto_model(model, ckpt_path, device=device)

        evaluate_medical_suite(
            run_name, model, tokenizer, full_bench,
            output_dir=out_dir, batch_size=batch_size, max_length=max_length, prompt_style="chat",
        )
        if controller is not None:
            controller.detach()
        del model, base_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return build_comparison_markdown(
        out_dir,
        baseline_run_name="00_base_1b_chat",
        title="Full Gate Medical Knowledge Suite (2,862 Qs: Full MedQA + 6 MMLU-Med + PubMedQA)",
        out_filename="full_gate_comparison.md",
    )


def build_phase2_3_scoreboard(
    results_dir: str | Path,
    *,
    baseline_run: str = "M1_1pass_sft",
) -> str:
    """Build combined Phase 2+3 scoreboard markdown with Perm-Mean, Dark-Memory, K=1 vs K=2 delta & McNemar p."""
    eval_dir = Path(results_dir) / "eval_fast"
    summary_files = sorted(eval_dir.glob("summary_*.json"))
    if not summary_files:
        return "No Phase 2/3 summary files found."

    bundles = [json.loads(f.read_text(encoding="utf-8")) for f in summary_files]
    eval_by_name = {
        f.stem.replace("eval_", ""): json.loads(f.read_text(encoding="utf-8"))
        for f in eval_dir.glob("eval_*.json")
    }
    base_eval = eval_by_name.get(baseline_run)

    lines = [
        "# Phase 2 & 3 Controlled Scoreboard (Standalone 1B Student, `chat` Format, 1,010 Qs)\n",
        "| Run | MedQA | MMLU Clin. | MMLU Prof. | MMLU Coll. | **Macro Avg** | NLL ↓ | Bias ↓ | Perm-Mean ↑ | Dark-Mem Rec. ↑ | K=1 → K=2 Δ | Gate | vs M1 McNemar p |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for b in bundles:
        name = b["run_name"]
        pb = b["per_benchmark"]
        perm_m = b.get("permutation_audit_200q", {}).get("permutation_mean_accuracy")
        perm_s = f"{perm_m*100:.1f}%" if perm_m is not None else "—"

        dm = b.get("dark_memory", {})
        dm_s = f"{dm['dark_memory_recovery_rate']*100:.1f}% ({dm['dark_memory_recovered']}/{dm['dark_memory_total']})" if dm else "—"

        ds = b.get("depth_scaling", {})
        if "K=1" in ds and "K=2" in ds:
            d_k = (ds["K=2"]["macro_avg"] - ds["K=1"]["macro_avg"]) * 100.0
            dk_s = f"{'+' if d_k >= 0 else ''}{d_k:.2f}"
        else:
            dk_s = "—"

        gs = b.get("gate_stats")
        gate_s = f"{gs['mean_signed_gate']:.2f}" if gs else "—"

        p_s = "—"
        if base_eval is not None and name in eval_by_name and name != baseline_run:
            cmp = compare_runs_mcnemar(base_eval, eval_by_name[name])
            p_s = f"{cmp['overall_mcnemar_p']:.4f} (+{cmp['overall_wrong_to_right']}/-{cmp['overall_right_to_wrong']})"

        lines.append(
            f"| `{name}` | {pb.get('medqa_usmle', 0)*100:.1f}% | {pb.get('mmlu_clinical_knowledge', 0)*100:.1f}% | "
            f"{pb.get('mmlu_professional_medicine', 0)*100:.1f}% | {pb.get('mmlu_college_medicine', 0)*100:.1f}% | "
            f"**{b['macro_avg_accuracy']*100:.1f}%** | {b['macro_mean_gold_nll']:.3f} | "
            f"{b['macro_letter_bias_l_inf']*100:.1f}% | {perm_s} | {dm_s} | {dk_s} | {gate_s} | {p_s} |"
        )

    md = "\n".join(lines) + "\n"
    (Path(results_dir) / "phase2_3_scoreboard.md").write_text(md, encoding="utf-8")
    return md
