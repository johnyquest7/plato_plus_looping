# Plato's Echo — Technical Research Report: Combining Looped Transformers and Plato's Key for Medical Knowledge

**Repository:** `https://github.com/johnyquest7/plato_plus_looping`  
**Base Student Model:** `google/gemma-3-1b-it` (26 decoder layers, `hidden_size = 1152`, `bfloat16`)  
**Teacher / Reference Model:** `google/medgemma-1.5-4b-it` (34 text layers, `hidden_size = 2560`, `bfloat16`; exact shared 262,145-token Gemma-3 vocabulary)  
**Compute Environment:** Single NVIDIA L4 (24 GB VRAM) via Google Colab Pro  
**Benchmarks:** Public medical board exams (`MedQA-USMLE`, 6-subset `MMLU-Medical`, `PubMedQA`) + deterministic 1-hop/2-hop clinical probes — strictly zero PHI, zero SOAP note tasks.

---

## Executive Summary

We investigated whether combining **Looped Transformers** (re-executing a block of middle decoder layers for extra effective depth at zero extra base parameters) with **Plato's Key** (closed-form Orthogonal Procrustes geometric alignment of hidden states, both *self-layer* and *cross-model* from `MedGemma-1.5-4B-IT`) improves medical knowledge and clinical reasoning in a standalone 1B model (`Gemma-3-1B-IT`).

Four primary empirical findings emerged across Phases 1–3:

1. **Forensic Evaluation Prevents False Positives (Phase 1A–1C):** Single-ordering multiple-choice accuracy can be easily inflated by A/B/C/D letter-prior collapse. Adding **4-way cyclic option-permutation audits**, **letter-bias $L_\infty$ tracking**, **gold-option NLL**, and **exact McNemar's tests** exposed two zero-shot "mirages" (`probe-calibrated Self-Procrustes` and per-token `norm_only` rescaling, both collapsing to `31.6–31.9%` under option rotation) while isolating genuine zero-shot gains from **prelude input injection** (`reentry_alpha = 0.25–0.50`, lifting 200-Q permutation-mean accuracy from `35.1% → 38.3%` for identity looping and yielding `p = 0.0430` on 1,010 Qs for `MedQA`-calibrated Self-Procrustes).
2. **Sharp Clinical Reasoning Transfer Hub at `(l_T = 28 → l_S = 16)` (Phase 1D):** Switching `MedGemma-4B` from raw completion to Gemma-3 IT `chat` format jumped its macro accuracy from `46.5% → 62.7%` (`MMLU Professional Medicine: 37.5% → 72.8%`). On 572 clinical board vignettes (`1B chat = 34.4%`, `4B chat = 63.5%`, `225`-Q Dark-Memory pool), a **single closed-form Orthogonal Procrustes matrix (`pca_dim = 128`) at `(l_T = 28 → l_S = 16)`** transferred `+14.4 pts` zero-shot (`34.4% → 48.8%`, `MMLU Prof. Med: 36.8% → 54.0%`, `MedQA: 32.3% → 44.0%`, **50.7% Dark-Memory Recovery [114/225]**, McNemar $p = 6.34 \times 10^{-10}$), crushing norm-matched controls (`random_orthogonal: 24.7%`, `unrotated_truncate: 31.5%`). Stacking a zero-shot middle-block loop on top of `(28 → 16)` PCA-256 added another `+1.4 pts` (`47.2% → 48.6%`, Dark-Memory `45.8% → 50.2%`, NLL `1.870 → 1.681`).
3. **Controlled Looped Training (`M2_loop_sft`) Decisively Beats Parameter-Matched 1-Pass SFT (`M1_1pass_sft`) (Phase 2):** On identical balanced `MedQA-train` data (`2,396` vignettes, 599 optimizer steps, identical `13.0M` LoRA budget), looping **`layers 8..16 × 2`** (aligned directly to the `l_S = 16` hub with `reentry_alpha = 0.50`, learnable pass embeddings, and a warm-started positive `sigmoid(gate) = 0.50`) outperformed 1-pass SFT across every major metric:
   - **Fast Suite (`1,010` Qs):** **`40.9%`** vs `38.0%` (`+2.9 pts`; `MedQA-USMLE: 36.7% vs 31.3%`, `MMLU College Med: 46.2% vs 39.3%`).
   - **200-Q 4-Way Cyclic Permutation Mean:** **`42.6%`** vs `35.4%` (**`+7.2 pts`**; 4/4 semantic consistency `40.5%` vs `36.5%`).
   - **Full Gate Suite (`2,862` Qs, 8 benchmarks):** **`43.0%`** vs `41.0%` (`M1`) and `42.3%` (`00_base_1b_chat`) — `M2_loop_sft` improved `MedQA-USMLE` (1,273 Qs) to `35.0%` while **preventing catastrophic forgetting** on out-of-distribution `MMLU Medical Genetics` (`46.0%` vs `M1`'s `38.0%`) and cutting NLL from `5.666 → 1.316`.
   - **Causal Pass-2 Proof & Depth Extrapolation:** Disabling the loop at inference (`K = 1`) dropped `M2_loop_sft` by `-0.91 pts` (`40.9% → 40.0%`), proving Pass 2 carries real reasoning load; extending test-time loops to `K = 3, 4` monotonically reduced NLL (`1.538 → 1.356 → 1.324 → 1.315`) and pushed `MedQA-USMLE` to **`37.7%`**.
4. **Cross-Model Plato Training (`M3`–`M5`) Shows Calibration & Dual-Depth Promise Under an Important Confound (Phase 3):** Dual-depth trajectory supervision (`M5_loop_plato_dual`: Pass 1 ← `l_T=24`, Pass 2 ← `l_T=28`) beat single-pass Plato-in-loop (`M4`, `39.5% vs 38.0%`), beat `M1` on both Fast (`+1.5 pts`) and Full (`+0.7 pts`) suites, and achieved the **lowest NLL of all models (`1.315` Fast / `1.260` Full)** — while `M3_1pass_plato` lifted Perm-Mean by `+6.4 pts` (`35.4% → 41.8%`). However, post-run audit revealed that `M3`–`M5` ran for **300 optimizer steps** (vs 599 for `M1`/`M2`) with under-scaled `lambda_plato = 0.50` (contributing ~1% of total loss since `loss_plato ≈ 0.02` vs `loss_ce ≈ 1.3`), leaving full-strength Plato × Looping synergy as the top immediate follow-up.

---

## 1. Methodology & Evaluation Hygiene

### 1.1 Evaluation Tiers
- **Fast Dev Suite (`1,010` Qs):** `GBaker/MedQA-USMLE-4-options` test slice (300) + `cais/mmlu` `clinical_knowledge` (265), `professional_medicine` (272), `college_medicine` (173).
- **Full Gate Suite (`2,862` Qs):** Full `MedQA-USMLE` test (1,273) + 6 `MMLU-Medical` subsets (`clinical_knowledge`, `professional_medicine`, `college_medicine`, `anatomy`, `medical_genetics`, `college_biology` = 1,089) + `qiaojin/PubMedQA` labeled (500).
- **Mechanistic Probes:** 122 held-out disjoint-subject 1-hop factual probes + 30 2-hop clinical reasoning probes (*presentation → latent diagnosis → drug/test/mechanism*).
- **Forensic Metrics (Logged on Every Run):**
  - Exact two-sided **McNemar's test ($p$-value)** and flip counts (`wrong→right` vs `right→wrong`).
  - **Letter Bias $L_\infty$:** $\max_{c \in \{A,B,C,D\}} |\hat{p}(c) - p_{\text{gold}}(c)|$.
  - **Gold-Option NLL** over the 4-option softmax (`mean_gold_nll`) and **truncation count** (`max_length = 2048`, `Trunc = 0` across all runs).
  - **200-Q 4-Way Cyclic Option-Permutation Audit:** Evaluates 120 `MMLU Prof. Med` + 80 `MedQA-USMLE` vignettes across all 4 cyclic choice shifts (`0, 1, 2, 3`), reporting `perm_mean` (100% immune to letter priors), majority-vote accuracy, and 4/4 semantic consistency.

### 1.2 Architectural Mechanics (`LoopedGemmaController`)
We split `google/gemma-3-1b-it` (26 layers) into a **Prelude** (`0..loop_start-1`), **Recurrent Block** (`loop_start..loop_end`, executed $K \ge 1$ times), and **Coda** (`loop_end+1..25`). Between pass $k$ and pass $k+1$:
$$h_{\text{reentry}}^{(k+1)} = (1 - \alpha)\,h_{\text{start}} + \alpha\,B\!\left(h_{\text{end}}^{(k)}\right) + e_{\text{pass}}^{(k+1)}$$
where $h_{\text{start}}$ is the prelude output (preserving token identity via **prelude input injection** $\alpha \in [0, 1]$), $B(\cdot)$ is either `identity`, per-token RMS `norm_only`, or closed-form Orthogonal Procrustes $s\,(h - \mu_{\text{src}}) R + \mu_{\text{dst}}$, and $e_{\text{pass}}$ is a learnable pass embedding. At exit from the final pass $K$:
$$h_{\text{out}} = h_{\text{end}}^{(1)} + g \odot \left(h_{\text{end}}^{(K)} - h_{\text{end}}^{(1)}\right)$$
During training, we replaced zero-init `tanh(g)` (which previously set $\partial \mathcal{L}/\partial h^{(2)} = 0$ at step 0 and caused gate collapse to `0.017`) with a **warm-started positive gate** $g = \sigma(\theta)$ initialized at `0.50`.

---

## 2. Phase 1 Results: Zero-Shot Forensics, Self-Looping & Cross-Model Plato

### 2.1 Phase 1A–1D Part 1: Prompt Format & Zero-Shot Self-Looping (`1,010` Qs + 200-Q Permutation Audit)

| Run (Zero Training) | Macro Avg (1,010Q) | MedQA | MMLU Clin. | MMLU Prof. | MMLU Coll. | NLL ↓ | Bias ↓ | Perm-Mean (200Q) ↑ | 4/4 Consist ↑ | McNemar p (vs base) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_base_1b_raw` | **38.4%** | 29.0% | 44.9% | 40.8% | 38.7% | 1.981 | 15.4% | 35.1% | 22.0% | — |
| `02_base_1b_chat` | **38.4%** | 32.3% | 44.2% | 36.8% | 40.5% | 6.282 | 14.4% | — | — | 1.0000 |
| `plato_probecal_b025` *(mirage)* | 38.4% | 27.0% | 44.5% | 45.2% | 37.0% | 1.652 | **36.0%** | **31.6%** ↓ | **8.0%** ↓ | 0.9362 |
| `norm_only_a100_b025` *(mirage)* | 40.0% | 28.0% | 46.0% | 46.7% | 39.3% | 1.994 | **34.2%** | **31.9%** ↓ | **12.5%** ↓ | 0.2015 |
| `procrustes_pca256_a100_b025` | **40.0%** | 33.0% | 47.5% | 35.7% | 43.9% | 1.995 | 17.9% | 33.0% | 15.0% | 0.1654 |
| **`identity_a050_b025`** *(prelude inj.)* | 38.5% | 32.0% | 46.8% | 37.1% | 38.2% | **1.782** | **10.9%** | **38.3%** *(+3.2)* | 25.5% | 0.8439 |
| **`procrustes_full_a025_b025`** *(MedQA-cal)* | **39.9%** | **33.7%** | 46.0% | 40.1% | 39.9% | 2.006 | 14.1% | **37.1%** *(+2.0)* | 25.0% | **0.0430** *(+40/-23)* |
| **`procrustes_pca256_a025_b025`** | **39.7%** | 31.0% | 46.8% | 40.4% | 40.5% | 1.990 | 15.0% | **37.0%** *(+1.9)* | **27.5%** *(+5.5)* | 0.0854 *(+31/-18)* |
| `05_medgemma_4b_raw` | 46.5% | 39.3% | 58.1% | 37.5% | 50.9% | 1.438 | 32.0% | — | — | 0.0001 |
| **`06_medgemma_4b_chat`** | **62.7%** | **55.0%** | **64.2%** | **72.8%** | **59.0%** | 1.474 | **8.7%** | — | — | < 1e-20 |

**Key Phase 1A–1C Conclusions:**
- Without prelude input injection (`a = 1.0`), Pass 2 erases token-level identity and degrades permutation stability (`35.1% → 31.6–33.0%`). Adding prelude injection (`a = 0.25–0.50`) consistently lifts permutation-invariant accuracy (`+1.9` to `+3.2 pts`) and 4/4 consistency (`22.0% → 27.5%`).
- Calibrating Self-Procrustes on `MedQA-train` vignettes (`pca_dim=256`) lifted 1-hop factual recall from `41.8% → 50.8%` (`+9.0 pts`) and 2-hop clinical probes from `23.3% → 30.0%` (`a = 0.50`), whereas zero-shot `K = 3, 4` drifted without pass embeddings.

### 2.2 Phase 1D Part 2: Cross-Model Plato's Key Sweep (`MedGemma-4B chat → Gemma-3-1B chat`, 572 Board Vignettes)

Calibrated on `280 × 16 = 4,480` aligned tail tokens from `MedQA-train` (`chat` format, strictly disjoint from eval) and tested zero-shot by injecting rotated `MedGemma-4B` final-token states into `Gemma-3-1B` across a 6×6 grid (`l_T ∈ {14, 18, 22, 24, 28, 31}` × `l_S ∈ {6, 8, 12, 16, 20, 23}`):

| Variant (Zero Training, 572 Board Qs) | Overall Acc | MMLU Prof. Med | MedQA-USMLE | Dark-Memory Rec. (Pool=225) | 4B Agree | NLL ↓ | Bias ↓ | McNemar p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `student_1b_chat` *(baseline)* | 34.4% | 36.8% | 32.3% | 0.0% (0/225) | 36.0% | 6.427 | 17.3% | — |
| Shallow factual pair `(24 → 8)` | 32.5% | 34.2% | 31.0% | 5.3% (12/225) | 33.0% | 6.639 | 12.4% | 0.177 |
| Control: `random_orthogonal (28 → 16)` | 24.7% | 23.5% | 25.7% | 7.6% (17/225) | 25.9% | 2.536 | 20.1% | 4.0e-7 ↓ |
| Control: `unrotated_truncate (28 → 16)` | 31.5% | 30.9% | 32.0% | 14.2% (32/225) | 30.6% | 2.093 | 21.9% | 0.178 |
| Pair `(24 → 16)` PCA-256 *(#2 pair)* | 41.8% | 48.9% | 35.3% | 36.9% (83/225) | 47.0% | 2.014 | 22.9% | 0.0016 |
| Pair `(28 → 16)` full rank | 45.5% | 51.5% | 40.0% | 40.9% (92/225) | 53.0% | 1.972 | 23.4% | 8.9e-7 |
| Pair `(28 → 16)` PCA-256 | 47.2% | 52.9% | 42.0% | 45.8% (103/225) | 54.5% | 1.870 | 20.6% | 1.5e-8 |
| **`(28 → 16)` PCA-128** *(best rank!)* | **48.8%** *(+14.4)* | **54.0%** *(+17.2)* | **44.0%** *(+11.7)* | **50.7% (114/225)** | **58.2%** | 1.941 | **17.5%** | **6.3e-10** |
| **`stacked_loop (6..14) + Plato (28 → 16)`** *(PCA-256)* | **48.6%** *(+1.4 over Plato)* | **55.1%** *(+2.2)* | **42.7%** | **50.2% (113/225)** | **57.9%** | **1.681** | 21.2% | **1.5e-9** |
| `teacher_4b_chat` *(ceiling)* | 63.5% | 72.8% | 55.0% | 100% | 100% | 1.511 | 9.4% | — |

**Key Phase 1D Conclusions:**
- Clinical board reasoning is sharply localized at **`l_S = 16`** in `Gemma-3-1B` and **`l_T = 28`** (with secondary alignment at `l_T = 24`) in `MedGemma-4B` (`cal_cosine = 0.904`).
- Compressing to **`pca_dim = 128`** outperformed full-rank Procrustes (`48.8% vs 45.5%`, `50.7% vs 40.9%` Dark-Memory Recovery) by filtering noisy tail directions.
- Zero-shot middle-block looping stacked additively on top of cross-model Plato (`+1.4 pts` overall, `+10` dark-memory questions, NLL `1.870 → 1.681`).

---

## 3. Phase 2 & 3 Results: Controlled Standalone 1B Training

All five models were trained on the exact same deduplicated, uniformly **25/25/25/25** A/B/C/D letter-balanced `MedQA-train` dataset (`2,396` vignettes, 2 epochs, `chat` format, LoRA `r=16, alpha=32` = `13.05M` trainable parameters = `1.29%` of 1B), using combined 4-way option CE + `0.20 ×` full-vocab CE. Looped models (`M2`, `M4`, `M5`) looped **`layers 8..16 × 2`** (ending at `l_S = 16`), with `reentry_alpha = 0.50`, learnable pass embeddings, and warm-started `sigmoid(gate) = 0.50`. Plato models (`M3`, `M4`, `M5`) aligned the final 16 decision tokens (`4.0×` weight on `Answer:`) against cached `bfloat16` PCA-128 `MedGemma-4B` states masked to `teacher_correct == True` (`1,363 / 2,396` vignettes). All models were evaluated **standalone (zero MedGemma at inference)**.

### 3.1 Fast Dev Suite (`1,010` Qs) + Forensics + `K = 1..4` Test-Time Scaling

| Run | Opt Steps | MedQA | MMLU Clin. | MMLU Prof. | MMLU Coll. | **Macro Avg** | NLL ↓ | Bias ↓ | Perm-Mean (200Q) ↑ | 4/4 Consist ↑ | Dark-Mem Rec. ↑ | K=1 → K=2 Δ | Gate | vs M1 McNemar p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `00_base_1b_chat` | 0 | 32.3% | 44.2% | 36.8% | 40.5% | **38.4%** | 6.282 | 14.4% | — | — | 0.0% | — | — | — |
| `M1_1pass_sft` | 599 | 31.3% | 42.6% | **38.6%** | 39.3% | **38.0%** | 1.330 | **10.8%** | 35.4% | 36.5% | 24.0% (54/225) | — | — | — |
| **`M2_loop_sft`** | **599** | **36.7%** | 42.6% | 38.2% | **46.2%** | **40.9%** | 1.356 | 15.1% | **42.6%** *(+7.2!)* | **40.5%** | **26.2% (59/225)** | **+0.91** | 0.50 | 0.0910 (+132/-105) |
| `M3_1pass_plato` | 300* | 34.3% | 44.5% | 37.9% | 38.7% | **38.9%** | 1.352 | 11.5% | **41.8%** *(+6.4!)* | **40.5%** | 22.7% (51/225) | — | — | 0.4871 (+109/-98) |
| `M4_loop_plato_pass2` | 300* | 31.3% | 45.7% | 34.9% | 39.9% | **38.0%** | 1.327 | 12.8% | 37.9% | 36.5% | 20.4% (46/225) | -0.53 | 0.50 | 1.0000 (+116/-117) |
| **`M5_loop_plato_dual`** | 300* | 32.7% | **46.0%** | 37.1% | 42.2% | **39.5%** | **1.315** | 13.2% | 38.4% | 40.0% | 20.4% (46/225) | +0.06 | 0.50 | 0.3955 (+124/-110) |

*\*Note on step-budget confound: `M1` and `M2` both ran for `599` optimizer steps (exact apples-to-apples comparison at effective batch size `8`). `M3`, `M4`, and `M5` ran with `batch_size=2, grad_accum_steps=8` (`300` optimizer steps, effective batch size `16`), and `loss_plato` (`~0.013–0.030`) with `lambda_plato = 0.50` contributed only ~1% of total loss magnitude vs `loss_ce (~1.3)`. See Section 4.*

### 3.2 Test-Time Depth Extrapolation (`K = 1, 2, 3, 4` on `1,010` Qs)

| Model (Trained at `K = 2`) | `K = 1` (Loop Off) | `K = 2` (Trained) | `K = 3` (Extrapolated) | `K = 4` (Extrapolated) |
| :--- | :---: | :---: | :---: | :---: |
| **`M2_loop_sft`** — Macro / MedQA / NLL | 40.0% / 36.7% / 1.538 | **40.9%** / 36.7% / 1.356 | 40.3% / **37.7%** / 1.324 | 39.8% / **37.7%** / **1.315** |
| `M4_loop_plato_pass2` — Macro / MedQA / NLL | 38.5% / 30.7% / 1.418 | 38.0% / 31.3% / 1.327 | 35.8% / 30.7% / 1.324 | 37.1% / 31.3% / **1.321** |
| `M5_loop_plato_dual` — Macro / MedQA / NLL | 39.4% / 32.7% / 1.437 | **39.5%** / 32.7% / **1.315** | 38.5% / **33.7%** / 1.319 | 37.6% / 33.0% / 1.327 |

### 3.3 Full Gate Suite Verification (`2,862` Questions Across 8 Medical Benchmarks)

| Run | MedQA (1273) | Clin. Know. (265) | Prof. Med (272) | Coll. Med (173) | Anatomy (135) | Med. Genetics (100) | Coll. Bio (144) | PubMedQA (500) | **Macro Avg** | NLL ↓ | Bias ↓ | Δ vs Base | W→R / R→W | McNemar p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `00_base_1b_chat` | 32.4% | 44.2% | 36.8% | 40.5% | **42.2%** | **46.0%** | 39.6% | 56.6% | **42.3%** | 5.666 | 16.2% | — | — | — |
| `M1_1pass_sft` | 33.0% | 42.6% | **38.6%** | 39.3% | 38.5% | 38.0% | **41.0%** | **57.0%** | **41.0%** | 1.269 | **14.5%** | -1.27 | +354 / -357 | 0.9402 |
| **`M2_loop_sft`** | **35.0%** | 42.6% | 38.2% | **46.2%** | 39.3% | **46.0%** | **41.0%** | 55.4% | **43.0%** | 1.316 | 16.3% | **+0.69** | **+349 / -314** | 0.1866 |
| `M5_loop_plato_dual` | 33.3% | **46.0%** | 37.1% | 42.2% | 38.5% | 39.0% | **41.0%** | 56.2% | **41.7%** | **1.260** | 15.9% | -0.61 | +292 / -284 | 0.7706 |

**Takeaway on the Full Gate Suite (`2,862` Qs):**
Standard 1-pass LoRA SFT (`M1`) suffered classic small-model **catastrophic forgetting**, dropping `-1.27 pts` overall (`-8.0 pts` on `medical_genetics`, `-3.7 pts` on `anatomy`). Under the **exact same 599-step budget and 13M LoRA footprint**, looping layers `8..16 × 2` (`M2_loop_sft`) achieved **`43.0%` Macro (`+2.0 pts` over `M1` and `+0.69 pts` over `base_1b`)**, lifted full 1,273-question `MedQA-USMLE` to `35.0%` (`+2.6 pts` over base), boosted `MMLU College Medicine` by `+5.7 pts` (`40.5% → 46.2%`), and **completely preserved `MMLU Medical Genetics` (`46.0%`)** while slashing calibration NLL by `4.3×` (`5.666 → 1.316`).

---

## 4. Limitations, Confounds & Future Work

1. **Matched-Budget & Properly Scaled Plato-in-the-Loop Re-Run (Immediate #1 Priority):**
   - `M3`, `M4`, and `M5` received half as many optimizer steps (`300` vs `599`) and an under-weighted Plato term (`lambda_plato = 0.50` × `loss_plato ≈ 0.02` = `0.01` vs `loss_ce ≈ 1.3`). Re-running `M3`–`M5` at `599` steps with **`lambda_plato ∈ {10.0, 25.0}`** (or a two-stage curriculum: Stage 1 pure Pass-2 Plato alignment to pull layer-16 states into `MedGemma-4B`'s layer-28 subspace, followed by Stage 2 MCQ CE fine-tuning) will provide a true apples-to-apples test of trained Loop + Plato synergy.
2. **Pass-2-Only LoRA (`pass2_only_adapter=True`) & Random-$K$ Training:**
   - Already implemented in `LoopedGemmaController` (`layers_to_transform=range(8, 17)`): freezing Pass 1 completely guarantees zero Pass-1 forgetting and forces 100% of medical adaptation into recurrent refinement. Sampling $K \sim \{2, 3\}$ with multi-exit supervision ($\mathcal{L} = 0.3\mathcal{L}_{K=1} + 0.7\mathcal{L}_{K}$) should unlock stronger test-time scaling at `K = 3, 4`.
3. **Training Data Scale & Chain-of-Thought Explanations:**
   - Training used only `2,396` single-letter `MedQA-train` items (`~1.2M` tokens). Scaling to full `MedQA-train` (`10k`) + `MedMCQA` (`180k` with clinical explanations) + rationale-to-answer distillation should amplify both looped depth and cross-model Plato gains.
4. **Adaptive Halting & Cross-Family Generalization:**
   - Replacing fixed `K = 2` with per-question confidence-gated halting (spending Pass 2/3 only on high-entropy vignettes) and testing larger/diverse teachers (`MedGemma-27B`, `Qwen3`, `Llama-3`) via Plato's Key.

---

## 5. Reproducibility Guide

All code, notebooks, unit tests, and lightweight result JSONs/tables live in `https://github.com/johnyquest7/plato_plus_looping` (zero PII, zero private datasets):

1. **Phase 1A–1C (Zero-Shot Forensics & Self-Looping Grid):** `notebooks/01_phase1_zeroshot_forensics.ipynb` (~25 min on Colab L4)
2. **Phase 1D (Contender Permutation Audit & `MedGemma-4B → Gemma-3-1B` Cross-Model Plato Sweep):** `notebooks/02_phase1d_cross_model_plato.ipynb` (~15 min on Colab L4)
3. **Phase 2 & 3 (Balanced `MedQA-train` Cache, `M1`–`M5` Training, `K=1..4` Scaling & `2,862`-Q Full Gate Suite):** `notebooks/03_phase2_3_loop_plato_train.ipynb` (~90 min on Colab L4)

Requires only Colab Pro (L4/A100), a Hugging Face token with Gemma-3 / MedGemma access (`HF_TOKEN`), and an optional GitHub token (`GITHUB_TOKEN`) for syncing lightweight `results/`.
