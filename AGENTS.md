# AGENTS.md — Project Context (`plato_plus_looping`)

## 1. Project Scope
* **Goal:** Explore combining **Looped Transformers** + **Plato's Key** (closed-form Orthogonal Procrustes geometric bridges — both *self-layer* and *cross-model* from `google/medgemma-1.5-4b-it`) to improve **medical knowledge & clinical reasoning** in `google/gemma-3-1b-it`.
* **Out of Scope:** Clinical SOAP note generation / `ACI-Bench` / `MedSynth` scribe evaluation.
* **Execution Environment:** Google Colab Pro (**L4 24 GB** or **A100 40 GB**; avoid T4 due to lack of native `bfloat16` Tensor Cores).

## 2. Strict Privacy & Zero-PII Rules
* Never write or commit hostnames, OS usernames, local filesystem paths, cloud storage account/folder names, Drive mount paths, real emails, or tokens anywhere in code, notebooks, JSON results, markdown files, or git author metadata.
* Always run `python -m plato_loop.privacy_guard .` before committing or pushing.
* Always use anonymized git author metadata (`plato-loop-research <research@users.noreply.github.com>`).
* Only public synthetic or benchmark datasets (`MedQA-USMLE`, `MMLU-Medical`, `MedMCQA`, `PubMedQA`) may ever be used.

## 3. Core Architecture & Engineering Invariants
* **Student:** `google/gemma-3-1b-it` (26 text layers, `hidden_size = 1152`, `bf16`).
* **Teacher / Reference:** `google/medgemma-1.5-4b-it` (34 text layers, `hidden_size = 2560`, `bf16`). Verified exact shared 262,145-token vocabulary.
* **Numerical Precision:** Always cache and accumulate Gemma-3 residual states in `bfloat16` or `float32` (never `float16`, which overflows on late-layer Gemma-3 activations).
* **Colab Compatibility:**
  * Always call `disable_broken_torchao_in_peft()` before PEFT operations.
  * Insert `src/` explicitly onto `sys.path` in Colab notebooks.
  * Keep gradient checkpointing **off** during hook-based multi-pass looped training (`batch_size=1` fits easily in L4 VRAM).
  * Never override Gemma-3's `generation_config.eos_token_id` when generating.
* **Mandatory Evaluation Forensics:** Every medical QA run logs per-question predictions, A/B/C/D letter distribution, truncation count, gold-option NLL/Brier score, and (for comparisons) exact flip counts + McNemar's test $p$-value.

## 4. Planned Phases
* **Phase 1:** Zero-shot forensics (bias, truncation, prompt format, permutation invariance) + bridge ablation (`identity` vs `norm_only` vs `procrustes_full` vs `procrustes_pca256`) + architecture grid (`reentry_alpha`, `blend`, `K=2..4`, layer bands).
* **Phase 2:** Looped medical QA adaptation (`MedQA-train` + `MedMCQA-train`) fixing the zero-init gate short-circuit (warm-started positive gate, pass embeddings, Pass-2-only LoRA, multi-exit deep supervision).
* **Phase 3:** Cross-model Plato's Key inside the loop (`MedGemma l_T=24 -> Gemma l_S=8` on Pass 2, and dual-depth `l_T=14/24` trajectory alignment; no KL logit distillation).
* **Phase 4:** Test-time depth scaling (`K = 1..4`) and dark-memory recovery analysis.
