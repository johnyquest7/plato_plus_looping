# Plato's Key + Looped Transformers for Medical Knowledge

Investigating whether combining **Looped Transformers** (recurrent middle-block execution for extra effective depth at zero extra base parameters) with **Plato's Key** (closed-form Orthogonal Procrustes geometric bridges — both *self-layer* and *cross-model* from `google/medgemma-1.5-4b-it`) improves **medical knowledge and clinical reasoning** in `google/gemma-3-1b-it`.

## Research Roadmap

1. **Phase 1 — Zero-Shot Forensics & Geometry Sweep** (`notebooks/01_phase1_zeroshot_forensics.ipynb`)
   - Forensic evaluation on `MedQA-USMLE` + `MMLU-Medical` (1,010 dev / 2,862 full Qs) with per-question flips, McNemar's test, A/B/C/D option-bias audit, choice-permutation invariance, and calibration metrics.
   - Controlled bridge ablation: `identity` vs. `norm_only` vs. `procrustes_full` vs. `procrustes_pca256`.
   - Architecture sweep: prelude input injection (`reentry_alpha`), exit blend, loop count (`K = 2, 3, 4`), and recurrent layer bands (`6..14`, `8..16`, `6..17`, `10..18`).
2. **Phase 2 — Medical QA Looped Adaptation**
   - Fixes the zero-init gate short-circuit via warm-started positive gates, learnable pass embeddings, Pass-2-only LoRA ("latent refinement adapter"), and deep multi-exit supervision on clean public medical QA (`MedQA-train`, `MedMCQA-train`).
3. **Phase 3 — Cross-Model Plato's Key × Looping**
   - Uses `MedGemma-1.5-4B-IT` geometric hidden-state alignment (`ProcrustesDistillationLoss`, rank-256 PCA in `bfloat16`, no KL logit distillation) inside the recurrent loop (Pass-2 alignment & dual-depth `l_T=14/24` trajectory alignment).
4. **Phase 4 — Test-Time Depth Scaling & Attribution**
   - Evaluates test-time loop extrapolation (`K = 1..4`) and dark-memory recovery.

## Repository Layout

```text
src/plato_loop/
├── privacy_guard.py     # Automated zero-PII, path, secret & binary file scanner
├── git_sync.py          # Colab -> GitHub results sync (enforces privacy_guard)
├── models.py            # Gemma-3 loader, text-layer accessor, residual hooks
├── procrustes.py        # Closed-form thin-SVD Procrustes + PCA + alignment loss
├── loop_controller.py   # Generalized K-pass Looped Gemma controller
├── med_eval.py          # Medical Knowledge Suite + McNemar, bias & permutation forensics
└── med_probes.py        # 1-hop & 2-hop clinical probes + dark-memory builder
notebooks/
└── 01_phase1_zeroshot_forensics.ipynb
tests/
└── test_core.py
results/                 # Lightweight JSON/MD/PNG experiment logs only
```

## Quick Start (Google Colab Pro — L4 / A100)

1. Open `notebooks/01_phase1_zeroshot_forensics.ipynb` in Google Colab (select **L4 24 GB** or **A100 40 GB** runtime).
2. Configure Colab Secrets: `HF_TOKEN` (with Gemma-3 / MedGemma license accepted) and `GITHUB_TOKEN` (fine-grained PAT for this repository).
3. Run cells top-to-bottom. Lightweight metrics and plots under `results/` are automatically scanned by `privacy_guard.py` before syncing back to GitHub.

## Privacy & Data Policy

- Only public medical benchmarks (`MedQA-USMLE`, `MMLU-Medical`, `MedMCQA`, `PubMedQA`, and deterministic synthetic probes) are used.
- `privacy_guard.py` blocks committing absolute host paths, cloud storage paths, usernames, emails, secrets, or binary weight files.
