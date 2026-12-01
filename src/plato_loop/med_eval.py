"""Medical Knowledge Evaluation Suite & Forensic Diagnostics (MedQA-USMLE + MMLU-Medical + PubMedQA).

Provides:
- Fast Dev Suite (1,010 Qs): MedQA-USMLE (300) + MMLU clinical_knowledge / professional_medicine / college_medicine
- Full Gate Suite (2,862 Qs): Full MedQA-USMLE (1,273) + 6 MMLU medical subsets (1,089) + PubMedQA labeled (500)
- Per-question forensics: accuracy, A/B/C/D letter-bias distribution, gold NLL, Brier score, truncation rate
- Exact two-sided McNemar's test & flip analysis (wrong->right vs right->wrong)
- 4-way cyclic option-permutation audit (separates genuine knowledge gain from letter-prior shifts)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional, Sequence

try:
    import numpy as np
except ImportError:  # pragma: no cover - allows pure-Python local unit tests
    np = None  # type: ignore

try:
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from tqdm import tqdm
except ImportError:  # pragma: no cover - allows pure-Python/NumPy local unit tests
    torch = None  # type: ignore
    F = None  # type: ignore
    load_dataset = None  # type: ignore
    tqdm = lambda x, **kw: x  # type: ignore


def _no_grad_if_torch(fn):
    return torch.no_grad()(fn) if torch is not None else fn

LETTERS = ("A", "B", "C", "D")
PromptStyle = Literal["raw", "chat"]

FAST_MMLU_SUBJECTS = ("clinical_knowledge", "professional_medicine", "college_medicine")
FULL_MMLU_SUBJECTS = (
    "clinical_knowledge",
    "professional_medicine",
    "college_medicine",
    "anatomy",
    "medical_genetics",
    "college_biology",
)


@dataclass(frozen=True)
class MedicalMCQ:
    qid: str
    benchmark: str
    question: str
    choices: tuple[str, ...]
    answer_idx: int  # 0 .. len(choices)-1


def rotate_mcq_choices(item: MedicalMCQ, shift: int) -> MedicalMCQ:
    """Cyclically rotate option order by `shift` positions while updating answer_idx."""
    n = len(item.choices)
    s = shift % n
    if s == 0:
        return item
    new_choices = tuple(item.choices[(i - s) % n] for i in range(n))
    new_ans = (item.answer_idx + s) % n
    return MedicalMCQ(
        qid=f"{item.qid}_rot{s}",
        benchmark=item.benchmark,
        question=item.question,
        choices=new_choices,
        answer_idx=new_ans,
    )


def load_medqa_usmle(
    split: str = "test",
    max_samples: Optional[int] = 300,
) -> list[MedicalMCQ]:
    """Load USMLE Step 1/2/3 4-option questions from GBaker/MedQA-USMLE-4-options."""
    ds_dict = load_dataset("GBaker/MedQA-USMLE-4-options")
    chosen_split = split if split in ds_dict else list(ds_dict.keys())[-1]
    ds = ds_dict[chosen_split]

    items: list[MedicalMCQ] = []
    for idx, row in enumerate(ds):
        opts = row["options"]
        if isinstance(opts, dict):
            choices = (str(opts["A"]), str(opts["B"]), str(opts["C"]), str(opts["D"]))
        else:
            choices = tuple(str(x) for x in opts[:4])

        ans_raw = row.get("answer_idx", row.get("answer"))
        if isinstance(ans_raw, int):
            ans_idx = ans_raw
        else:
            ans_str = str(ans_raw).strip().upper()
            if ans_str in LETTERS:
                ans_idx = LETTERS.index(ans_str)
            else:
                ans_idx = next(
                    (i for i, c in enumerate(choices) if c.strip().lower() == ans_str.lower()),
                    0,
                )

        items.append(
            MedicalMCQ(
                qid=f"medqa_{chosen_split}_{idx:04d}",
                benchmark="medqa_usmle",
                question=str(row["question"]).strip(),
                choices=choices,
                answer_idx=ans_idx,
            )
        )
        if max_samples is not None and len(items) >= max_samples:
            break
    return items


def load_mmlu_medical(
    subjects: Sequence[str] = FAST_MMLU_SUBJECTS,
    max_per_subject: Optional[int] = None,
) -> dict[str, list[MedicalMCQ]]:
    """Load MMLU medical subsets from cais/mmlu."""
    by_subj: dict[str, list[MedicalMCQ]] = {}
    for subj in subjects:
        ds_dict = load_dataset("cais/mmlu", subj)
        split = "test" if "test" in ds_dict else list(ds_dict.keys())[-1]
        ds = ds_dict[split]

        items: list[MedicalMCQ] = []
        for idx, row in enumerate(ds):
            choices = tuple(str(x) for x in row["choices"][:4])
            ans_idx = int(row["answer"])
            items.append(
                MedicalMCQ(
                    qid=f"mmlu_{subj}_{idx:04d}",
                    benchmark=f"mmlu_{subj}",
                    question=str(row["question"]).strip(),
                    choices=choices,
                    answer_idx=ans_idx,
                )
            )
            if max_per_subject is not None and len(items) >= max_per_subject:
                break
        by_subj[f"mmlu_{subj}"] = items
    return by_subj


def load_pubmedqa_labeled(max_samples: Optional[int] = 500) -> list[MedicalMCQ]:
    """Load qiaojin/PubMedQA (pqa_labeled) as 3-option (Yes / No / Maybe) medical MCQs."""
    ds_dict = load_dataset("qiaojin/PubMedQA", "pqa_labeled")
    split = "train" if "train" in ds_dict else list(ds_dict.keys())[0]
    ds = ds_dict[split]

    label_map = {"yes": 0, "no": 1, "maybe": 2}
    items: list[MedicalMCQ] = []
    # Use deterministic tail slice if max_samples < len(ds)
    rows = list(ds)
    if max_samples is not None:
        rows = rows[-max_samples:]

    for idx, row in enumerate(rows):
        decision = str(row["final_decision"]).strip().lower()
        if decision not in label_map:
            continue
        ctx = row.get("context", {})
        contexts = ctx.get("contexts", []) if isinstance(ctx, dict) else []
        abstract = " ".join(str(c).strip() for c in contexts)
        q_text = f"Context: {abstract}\nQuestion: {str(row['question']).strip()}"
        items.append(
            MedicalMCQ(
                qid=f"pubmedqa_{idx:04d}",
                benchmark="pubmedqa",
                question=q_text,
                choices=("Yes", "No", "Maybe"),
                answer_idx=label_map[decision],
            )
        )
    return items


def load_fast_medical_benchmarks(medqa_samples: int = 300) -> dict[str, list[MedicalMCQ]]:
    """Fast Dev Suite (1,010 Qs): MedQA-USMLE (300) + 3 core MMLU-Medical subsets (710)."""
    benchmarks: dict[str, list[MedicalMCQ]] = {"medqa_usmle": load_medqa_usmle(split="test", max_samples=medqa_samples)}
    benchmarks.update(load_mmlu_medical(subjects=FAST_MMLU_SUBJECTS))
    total = sum(len(v) for v in benchmarks.values())
    print(f"[MedEval:fast] Loaded {total} questions across {list(benchmarks.keys())}")
    return benchmarks


def load_full_medical_benchmarks() -> dict[str, list[MedicalMCQ]]:
    """Full Gate Suite (2,862 Qs): Full MedQA-USMLE + 6 MMLU-Medical subsets + PubMedQA (500)."""
    benchmarks: dict[str, list[MedicalMCQ]] = {"medqa_usmle": load_medqa_usmle(split="test", max_samples=None)}
    benchmarks.update(load_mmlu_medical(subjects=FULL_MMLU_SUBJECTS))
    benchmarks["pubmedqa"] = load_pubmedqa_labeled(max_samples=500)
    total = sum(len(v) for v in benchmarks.values())
    print(f"[MedEval:full] Loaded {total} questions across {list(benchmarks.keys())}")
    return benchmarks


def load_medqa_train_calibration_prompts(max_samples: int = 200) -> list[str]:
    """Load formatted MedQA-USMLE train prompts strictly for Self-Procrustes calibration (zero test overlap)."""
    train_items = load_medqa_usmle(split="train", max_samples=max_samples)
    return [format_mcq_prompt(item, prompt_style="raw") for item in train_items]


def format_mcq_prompt(
    item: MedicalMCQ,
    *,
    prompt_style: PromptStyle = "raw",
    tokenizer=None,
) -> str:
    """Format a medical MCQ as either raw completion or Gemma-3 IT chat turn ending before the answer letter."""
    n_opts = len(item.choices)
    opt_letters = LETTERS[:n_opts]
    letters_str = ", ".join(opt_letters[:-1]) + f", or {opt_letters[-1]}"
    opts_block = "\n".join(f"{let}. {txt}" for let, txt in zip(opt_letters, item.choices))
    body = (
        "The following is a multiple-choice medical knowledge question. "
        f"Select the single best answer ({letters_str}).\n\n"
        f"Question: {item.question}\n"
        f"{opts_block}\n"
    )
    if prompt_style == "raw":
        return body + "Answer:"

    if prompt_style == "chat":
        user_msg = body + "Respond with only the single best option letter."
        if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
            return rendered + "Answer:"
        return f"<start_of_turn>user\n{user_msg}<end_of_turn>\n<start_of_turn>model\nAnswer:"

    raise ValueError(f"Unsupported prompt_style: {prompt_style}")


def _get_option_token_ids(tokenizer, n_options: int = 4) -> list[list[int]]:
    per_letter: list[list[int]] = []
    for letter in LETTERS[:n_options]:
        cand_ids = set()
        for variant in (f" {letter}", letter):
            ids = tokenizer.encode(variant, add_special_tokens=False)
            if len(ids) == 1:
                cand_ids.add(ids[0])
            elif ids:
                cand_ids.add(ids[-1])
        per_letter.append(sorted(cand_ids))
    return per_letter


def exact_mcnemar_pvalue(b_wrong_to_right: int, c_right_to_wrong: int) -> float:
    """Exact two-sided McNemar's test p-value using binomial tail (pure Python, zero deps)."""
    n = int(b_wrong_to_right) + int(c_right_to_wrong)
    if n == 0:
        return 1.0
    k = min(int(b_wrong_to_right), int(c_right_to_wrong))
    # Two-sided exact binomial p = 2 * sum_{i=0..k} C(n, i) * 0.5^n
    # Use log-sum-exp for large n numerical stability
    log_half_n = -n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_term = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        tail += math.exp(log_term)
    return min(1.0, 2.0 * tail)


def summarize_mcq_predictions(
    records: Sequence[dict],
    n_options: int = 4,
) -> dict:
    """Compute forensic summary metrics from per-question prediction records."""
    total = len(records)
    if total == 0:
        return {"accuracy": 0.0, "correct": 0, "total": 0}

    letters = LETTERS[:n_options]
    pred_counts = {let: 0 for let in letters}
    gold_counts = {let: 0 for let in letters}
    correct = 0
    truncated = 0
    nlls: list[float] = []
    briers: list[float] = []
    margins: list[float] = []

    for rec in records:
        p = int(rec["pred"])
        g = int(rec["gold"])
        correct += int(p == g)
        truncated += int(bool(rec.get("truncated", False)))
        pred_counts[letters[p]] += 1
        gold_counts[letters[g]] += 1
        prob = max(float(rec.get("gold_prob", 1.0 / n_options)), 1e-12)
        nlls.append(-math.log(prob))
        if "brier" in rec:
            briers.append(float(rec["brier"]))
        if "margin" in rec:
            margins.append(float(rec["margin"]))

    pred_fracs = {k: round(v / total, 4) for k, v in pred_counts.items()}
    gold_fracs = {k: round(v / total, 4) for k, v in gold_counts.items()}
    max_bias_dev = max(abs(pred_fracs[k] - gold_fracs[k]) for k in letters)

    return {
        "accuracy": correct / total,
        "correct": correct,
        "total": total,
        "mean_gold_nll": float(sum(nlls) / len(nlls)),
        "brier_score": float(sum(briers) / len(briers)) if briers else None,
        "mean_logit_margin": float(sum(margins) / len(margins)) if margins else None,
        "truncated_count": truncated,
        "truncated_rate": truncated / total,
        "pred_distribution": pred_counts,
        "pred_fractions": pred_fracs,
        "gold_fractions": gold_fracs,
        "letter_bias_l_inf": float(max_bias_dev),
    }


def compare_runs_mcnemar(
    baseline_result: dict,
    candidate_result: dict,
) -> dict:
    """Compare two suite results with per-benchmark and overall flip counts + exact McNemar p-values."""
    per_bench: dict[str, dict] = {}
    tot_w2r = 0
    tot_r2w = 0
    tot_both_r = 0
    tot_both_w = 0

    for b_name, base_b in baseline_result.get("benchmarks", {}).items():
        if b_name not in candidate_result.get("benchmarks", {}):
            continue
        cand_b = candidate_result["benchmarks"][b_name]
        base_preds = {r["qid"]: r for r in base_b.get("predictions", [])}
        cand_preds = {r["qid"]: r for r in cand_b.get("predictions", [])}
        common_qids = sorted(set(base_preds.keys()) & set(cand_preds.keys()))

        w2r = r2w = both_r = both_w = 0
        for qid in common_qids:
            b_ok = int(base_preds[qid]["pred"] == base_preds[qid]["gold"])
            c_ok = int(cand_preds[qid]["pred"] == cand_preds[qid]["gold"])
            if b_ok == 0 and c_ok == 1:
                w2r += 1
            elif b_ok == 1 and c_ok == 0:
                r2w += 1
            elif b_ok == 1 and c_ok == 1:
                both_r += 1
            else:
                both_w += 1

        tot_w2r += w2r
        tot_r2w += r2w
        tot_both_r += both_r
        tot_both_w += both_w

        n_q = max(1, len(common_qids))
        per_bench[b_name] = {
            "n_common": len(common_qids),
            "baseline_acc": base_b["accuracy"],
            "candidate_acc": cand_b["accuracy"],
            "delta_pts": (cand_b["accuracy"] - base_b["accuracy"]) * 100.0,
            "wrong_to_right": w2r,
            "right_to_wrong": r2w,
            "net_flips": w2r - r2w,
            "both_right": both_r,
            "both_wrong": both_w,
            "mcnemar_p": exact_mcnemar_pvalue(w2r, r2w),
            "delta_nll": (cand_b.get("mean_gold_nll", 0.0) - base_b.get("mean_gold_nll", 0.0)),
            "candidate_letter_bias": cand_b.get("letter_bias_l_inf"),
            "flip_rate": (w2r + r2w) / n_q,
        }

    return {
        "baseline_run": baseline_result.get("run_name"),
        "candidate_run": candidate_result.get("run_name"),
        "macro_delta_pts": (
            candidate_result.get("macro_avg_accuracy", 0.0)
            - baseline_result.get("macro_avg_accuracy", 0.0)
        ) * 100.0,
        "micro_delta_pts": (
            candidate_result.get("micro_avg_accuracy", 0.0)
            - baseline_result.get("micro_avg_accuracy", 0.0)
        ) * 100.0,
        "overall_wrong_to_right": tot_w2r,
        "overall_right_to_wrong": tot_r2w,
        "overall_net_flips": tot_w2r - tot_r2w,
        "overall_mcnemar_p": exact_mcnemar_pvalue(tot_w2r, tot_r2w),
        "per_benchmark": per_bench,
    }


@_no_grad_if_torch
def evaluate_mcq_list(
    model,
    tokenizer,
    items: Sequence[MedicalMCQ],
    *,
    batch_size: int = 8,
    max_length: int = 2048,
    prompt_style: PromptStyle = "raw",
    include_predictions: bool = True,
) -> dict:
    """Score a list of MedicalMCQ items via exact log-likelihood over option letters with full forensics."""
    if not items:
        return {"accuracy": 0.0, "correct": 0, "total": 0, "predictions": []}

    device = next(model.parameters()).device
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    n_options = len(items[0].choices)
    opt_ids = _get_option_token_ids(tokenizer, n_options=n_options)
    records: list[dict] = []

    for start in tqdm(
        range(0, len(items), batch_size),
        desc=f"Scoring {items[0].benchmark} ({prompt_style})",
        leave=False,
    ):
        batch = items[start : start + batch_size]
        prompts = [format_mcq_prompt(x, prompt_style=prompt_style, tokenizer=tokenizer) for x in batch]

        # Check untruncated token lengths to detect silent truncation
        raw_lens = [len(tokenizer.encode(p, add_special_tokens=True)) for p in prompts]
        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(device)

        out = model(**enc, use_cache=False)
        last_logits = out.logits[:, -1, :].float()  # (B, V)

        scores = []
        for ids in opt_ids:
            scores.append(last_logits[:, ids].max(dim=-1).values)
        score_mat = torch.stack(scores, dim=-1)  # (B, n_options)
        probs = F.softmax(score_mat, dim=-1)
        sorted_scores, _ = torch.sort(score_mat, dim=-1, descending=True)
        margins = (sorted_scores[:, 0] - sorted_scores[:, 1]).cpu().tolist()
        preds = score_mat.argmax(dim=-1).cpu().tolist()
        probs_np = probs.cpu().numpy()

        for b_idx, item in enumerate(batch):
            p_vec = probs_np[b_idx]
            one_hot = np.zeros(n_options, dtype=np.float64)
            one_hot[item.answer_idx] = 1.0
            brier = float(np.mean((p_vec - one_hot) ** 2))
            records.append(
                {
                    "qid": item.qid,
                    "gold": int(item.answer_idx),
                    "pred": int(preds[b_idx]),
                    "gold_prob": round(float(p_vec[item.answer_idx]), 5),
                    "margin": round(float(margins[b_idx]), 4),
                    "brier": round(brier, 5),
                    "truncated": bool(raw_lens[b_idx] > max_length),
                }
            )

    summary = summarize_mcq_predictions(records, n_options=n_options)
    if include_predictions:
        summary["predictions"] = records
    return summary


@_no_grad_if_torch
def evaluate_permutation_invariance(
    model,
    tokenizer,
    items: Sequence[MedicalMCQ],
    *,
    batch_size: int = 8,
    max_length: int = 2048,
    prompt_style: PromptStyle = "raw",
) -> dict:
    """Evaluate 4-way cyclic option rotations to separate real medical knowledge from letter-bias shifts."""
    if not items:
        return {}
    n_opts = len(items[0].choices)
    shift_accs: list[float] = []
    # Map base qid -> list of semantic choice indices selected across rotations
    semantic_picks: dict[str, list[int]] = {it.qid: [] for it in items}

    for shift in range(n_opts):
        rotated = [rotate_mcq_choices(it, shift) for it in items]
        res = evaluate_mcq_list(
            model,
            tokenizer,
            rotated,
            batch_size=batch_size,
            max_length=max_length,
            prompt_style=prompt_style,
            include_predictions=True,
        )
        shift_accs.append(float(res["accuracy"]))
        for base_it, rec in zip(items, res["predictions"]):
            # Undo rotation to recover original semantic option index
            orig_semantic = (int(rec["pred"]) - shift) % n_opts
            semantic_picks[base_it.qid].append(orig_semantic)

    # Consistency = fraction of questions where model picks the exact same semantic answer across all rotations
    fully_consistent = sum(1 for picks in semantic_picks.values() if len(set(picks)) == 1)
    # Majority-vote semantic accuracy across the 4 rotations
    maj_correct = 0
    for it in items:
        picks = semantic_picks[it.qid]
        maj = max(set(picks), key=picks.count)
        maj_correct += int(maj == it.answer_idx)

    return {
        "n_questions": len(items),
        "n_rotations": n_opts,
        "accuracy_by_shift": [round(a, 5) for a in shift_accs],
        "shift0_accuracy": float(shift_accs[0]),
        "permutation_mean_accuracy": float(np.mean(shift_accs)),
        "permutation_std_accuracy": float(np.std(shift_accs)),
        "majority_vote_accuracy": maj_correct / len(items),
        "full_consistency_rate": fully_consistent / len(items),
    }


def evaluate_medical_suite(
    run_name: str,
    model,
    tokenizer,
    benchmarks: dict[str, list[MedicalMCQ]],
    *,
    output_dir: str | Path = "results/phase1_forensics",
    batch_size: int = 8,
    max_length: int = 2048,
    prompt_style: PromptStyle = "raw",
    extra_meta: Optional[dict] = None,
    save_predictions: bool = True,
) -> dict:
    """Evaluate a loaded model across all benchmark subsets and save sanitized JSON (no local paths)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scores: dict[str, dict] = {}
    for b_name, items in benchmarks.items():
        scores[b_name] = evaluate_mcq_list(
            model,
            tokenizer,
            items,
            batch_size=batch_size,
            max_length=max_length,
            prompt_style=prompt_style,
            include_predictions=save_predictions,
        )

    accs = [v["accuracy"] for v in scores.values()]
    nlls = [v["mean_gold_nll"] for v in scores.values()]
    biases = [v["letter_bias_l_inf"] for v in scores.values()]
    total_correct = sum(v["correct"] for v in scores.values())
    total_q = sum(v["total"] for v in scores.values())
    total_trunc = sum(v["truncated_count"] for v in scores.values())

    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "prompt_style": prompt_style,
        "max_length": int(max_length),
        "macro_avg_accuracy": float(np.mean(accs)),
        "micro_avg_accuracy": total_correct / max(1, total_q),
        "macro_mean_gold_nll": float(np.mean(nlls)),
        "macro_letter_bias_l_inf": float(np.mean(biases)),
        "total_questions": total_q,
        "total_truncated": total_trunc,
        "benchmarks": scores,
        "meta": extra_meta or {},
    }
    (out_dir / f"eval_{run_name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"[MedEval:{run_name}] Macro={result['macro_avg_accuracy']*100:.1f}% "
        f"(NLL={result['macro_mean_gold_nll']:.3f}, Bias={result['macro_letter_bias_l_inf']*100:.1f}%, Trunc={total_trunc}) | "
        + " | ".join(f"{k}: {v['accuracy']*100:.1f}%" for k, v in scores.items())
    )
    return result


def build_comparison_markdown(
    results_dir: str | Path,
    *,
    baseline_run_name: Optional[str] = None,
    title: str = "Medical Knowledge Evaluation Summary",
    out_filename: str = "comparison_table.md",
) -> str:
    """Aggregate eval_*.json files into a markdown table with optional McNemar p-values vs. baseline."""
    d = Path(results_dir)
    files = sorted(d.glob("eval_*.json"))
    runs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    if not runs:
        return "No evaluation results found."

    baseline = None
    if baseline_run_name is not None:
        baseline = next((r for r in runs if r["run_name"] == baseline_run_name), None)

    bench_names = list(runs[0]["benchmarks"].keys())
    cols = ["Run", *bench_names, "**Macro Avg**", "NLL ↓", "Letter Bias ↓"]
    if baseline is not None:
        cols.extend(["Δ Macro", "W→R / R→W", "McNemar p"])

    header = "| " + " | ".join(cols) + " |"
    sep = "| :--- | " + " | ".join([":---:"] * (len(cols) - 1)) + " |"
    lines = [f"# {title}\n", header, sep]

    for r in runs:
        row = [f"`{r['run_name']}`"]
        for b in bench_names:
            row.append(f"{r['benchmarks'][b]['accuracy']*100:.1f}%")
        row.append(f"**{r['macro_avg_accuracy']*100:.1f}%**")
        row.append(f"{r.get('macro_mean_gold_nll', 0.0):.3f}")
        row.append(f"{r.get('macro_letter_bias_l_inf', 0.0)*100:.1f}%")

        if baseline is not None:
            if r["run_name"] == baseline["run_name"]:
                row.extend(["—", "—", "—"])
            else:
                cmp = compare_runs_mcnemar(baseline, r)
                sign = "+" if cmp["macro_delta_pts"] >= 0 else ""
                row.append(f"{sign}{cmp['macro_delta_pts']:.2f}")
                row.append(f"+{cmp['overall_wrong_to_right']} / -{cmp['overall_right_to_wrong']}")
                row.append(f"{cmp['overall_mcnemar_p']:.4f}")

        lines.append("| " + " | ".join(row) + " |")

    md = "\n".join(lines) + "\n"
    (d / out_filename).write_text(md, encoding="utf-8")
    return md
