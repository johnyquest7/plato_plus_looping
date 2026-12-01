# Plato's Echo: Looped Transformers + Plato's Key for Medical Knowledge

**Plato's Echo** combines **Looped Transformers** (recurrent middle-block execution for extra effective depth at zero extra base parameters) with **Plato's Key** (closed-form Orthogonal Procrustes geometric alignment — both *self-layer* and *cross-model* from `google/medgemma-1.5-4b-it`) to locate where clinical reasoning lives and improve **medical knowledge** in a standalone 1B model (`google/gemma-3-1b-it`).

* **Technical Research Report:** [`REPORT.md`](REPORT.md)
* **Accessible Blog Post:** [`BLOG_POST.md`](BLOG_POST.md)

## Headline Results

### 1. Zero-Shot Cross-Model Plato Breakthrough (`MedGemma-4B chat → Gemma-3-1B chat`, 572 Board Vignettes)
A single closed-form Orthogonal Procrustes rotation (`pca_dim = 128`) at **`(l_T = 28 → l_S = 16)`** — with **zero training** — recovered **over half (`50.7%`)** of MedGemma-4B's dark memory:

| Zero-Training Variant | Overall (572Q) | MMLU Prof. Med | MedQA-USMLE | Dark-Memory Rec. (Pool=225) | McNemar p |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `student_1b_chat` *(baseline)* | 34.4% | 36.8% | 32.3% | 0.0% (0/225) | — |
| Control: `random_orthogonal (28 → 16)` | 24.7% | 23.5% | 25.7% | 7.6% (17/225) | 4.0e-7 ↓ |
| **`(28 → 16)` PCA-128** | **48.8%** *(+14.4)* | **54.0%** *(+17.2)* | **44.0%** *(+11.7)* | **50.7% (114/225)** | **6.3e-10** |
| **`stacked_loop (6..14) + Plato (28 → 16)`** *(PCA-256)* | **48.6%** *(+1.4 over PCA-256)* | **55.1%** | 42.7% | **50.2% (113/225)** | **1.5e-9** |
| `teacher_4b_chat` *(ceiling)* | 63.5% | 72.8% | 55.0% | 100% | — |

### 2. Standalone 1B Training (`Layers 8..16 × 2`, Zero Teacher at Inference)
On identical balanced `MedQA-train` data (`2,396` vignettes, `13.0M` LoRA budget), looped training (`M2_loop_sft`) beat parameter-matched 1-pass SFT (`M1_1pass_sft`) across every major metric and prevented catastrophic forgetting on unseen medical subjects:

| Standalone 1B Model | Fast Suite (1,010 Qs) | 4-Way Shuffled Avg (200Q) | Full Gate Suite (2,862 Qs, 8 Exams) | Full MedQA (1,273 Qs) | Unseen Med. Genetics | NLL ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `00_base_1b_chat` *(untrained)* | 38.4% | — | 42.3% | 32.4% | **46.0%** | 5.666 |
| `M1_1pass_sft` *(1-pass LoRA, 599 steps)* | 38.0% | 35.4% | 41.0% *(-1.3)* | 33.0% | 38.0% *(-8.0)* | 1.269 |
| **`M2_loop_sft` *(looped 8..16 × 2, 599 steps)*** | **40.9%** *(+2.9)* | **42.6%** *(+7.2)* | **43.0%** *(+2.0 vs M1)* | **35.0%** *(K=3,4: 37.7% dev)* | **46.0%** *(zero forgetting!)* | 1.316 |
| `M5_loop_plato_dual` *(dual-depth, 300 steps\*)* | 39.5% *(+1.5)* | 38.4% | 41.7% *(+0.7 vs M1)* | 33.3% | 39.0% | **1.260** |

*\*See [`REPORT.md`](REPORT.md) Section 4 for the step-budget and loss-weight analysis on `M3`–`M5`.*

## Reproducing in Google Colab Pro (Single L4 / A100 GPU)

1. **Phase 1A–1C — Zero-Shot Forensics & Self-Looping (~25 min):** [`notebooks/01_phase1_zeroshot_forensics.ipynb`](notebooks/01_phase1_zeroshot_forensics.ipynb)
2. **Phase 1D — Permutation Audit & Cross-Model Plato Sweep (~15 min):** [`notebooks/02_phase1d_cross_model_plato.ipynb`](notebooks/02_phase1d_cross_model_plato.ipynb)
3. **Phase 2 & 3 — Standalone 1B Training, `K=1..4` Scaling & 2,862-Q Full Gate Suite (~80 min):** [`notebooks/03_phase2_3_loop_plato_train.ipynb`](notebooks/03_phase2_3_loop_plato_train.ipynb)

Configure Colab Secrets `HF_TOKEN` (Gemma-3 / MedGemma license accepted) and optionally `GITHUB_TOKEN` before running.

## Privacy & Data Policy

- Only public medical benchmarks (`MedQA-USMLE`, `MMLU-Medical`, `MedMCQA`, `PubMedQA`, and deterministic synthetic probes) are used.
- `src/plato_loop/privacy_guard.py` automatically blocks committing hostnames, usernames, local/cloud paths, personal emails, tokens, or binary weights.
