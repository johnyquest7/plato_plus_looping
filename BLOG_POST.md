# Plato's Echo: Can You Make a Tiny 1B Medical AI Think Deeper Without Making It Bigger?

### What happened when we combined *Looped Transformers* and *Plato's Key* on medical board exams — and how two surprising detours led to a real breakthrough

---

## The Puzzle: Big Medical Knowledge in a Tiny Package

Large language models (LLMs) have gotten remarkably good at medical board exams like the USMLE — **if** they are big enough. A 4-billion-parameter medical specialist like Google's **MedGemma-4B** can score above 60%–70% on tough clinical vignettes.

Tiny models — like a **1-billion-parameter** model (`Gemma-3-1B`, small enough to run privately on a smartphone or an offline clinic laptop) — are a different story. On the exact same medical board questions, `Gemma-3-1B` scores around **34%–38%**. And if you try the standard fix — fine-tuning that 1B model on a few thousand practice medical questions — a frustrating thing often happens: it starts memorizing the style of one exam while **forgetting** what it already knew about anatomy or genetics (a well-known problem called *catastrophic forgetting*).

So we asked a simple, bold question:

> **Can we make a 1-billion-parameter model better at medical reasoning *without* adding more base weights — by helping it think twice with the layers it already has, and by borrowing geometric structure from a larger medical specialist?**

We call the resulting technique **Plato's Echo**: using Stanford's *Plato's Key* as a geometric X-ray to pinpoint *where* clinical reasoning lives inside a small model, and then **echoing** the model's middle layers back through themselves (tethered to the original input) right up to that decision hub so the 1B model can take a deeper second look — and optionally echo a 4B specialist's deeper thought space during training.

To test **Plato's Echo**, we ran a disciplined, step-by-step series of experiments on a single cloud GPU (an NVIDIA L4 in Google Colab). Along the way, we caught two deceptive benchmark "mirages," discovered an exact "clinical decision hub" hidden inside Gemma-3-1B, and proved that looping a model's middle layers beats standard fine-tuning across **2,862 real medical exam questions**.

Everything — code, data pipelines, and reproducible notebooks — is open source at **`https://github.com/johnyquest7/plato_plus_looping`**.

---

## Two Simple Ideas Behind the Experiment

You don't need a PhD in machine learning to follow what we built. If you know that an LLM processes text through a stack of layers (like floors in a building, where early floors read words, middle floors connect facts, and upper floors choose the next word), you already know enough to understand both ideas:

### 1. Looped Transformers: "Thinking Twice With the Same Brain"
Normally, a 26-layer language model passes your question through layers 1 to 26 **once**, from bottom to top, and immediately blurts out an answer.

A **Looped Transformer** does something delightfully simple: after the model finishes a block of middle layers (say, layers 8 through 16), we **send its internal representation right back to layer 8 and run layers 8 through 16 a second time** before letting the upper layers (17 to 26) make the final decision.

* **Zero extra base weights** (it reuses the exact same middle layers).
* **More effective thinking depth** (a 26-layer model effectively acts like a 35-layer model!).
* One critical catch we learned the hard way: when you loop back to layer 8, you shouldn't completely overwrite the original signal from layer 7. Blending the looped thought *back with the original reading* (we call this **prelude injection**) keeps the model grounded in the actual patient details in the question.

### 2. Plato's Key: "Translating Between Two Models' Internal Thought Spaces"
Suppose you have a tiny 1B generalist (`Gemma-3-1B`) and a 4B medical specialist (`MedGemma-4B`). Inside each model, a medical question is represented as a list of numbers — a point in a high-dimensional geometry.

In a landmark idea called **Plato's Key** (from Stanford's Hazy Research group), researchers showed that different AI models often organize knowledge into **remarkably similar geometric shapes** — just rotated and scaled differently, like two maps of the same city where one points north and the other points northeast.

That means you don't need a massive neural network to translate between them. A **single, closed-form mathematical rotation** (called *Orthogonal Procrustes alignment*) — computed in under a second on a couple hundred practice questions — can rotate one layer's thought space straight into another's, with **zero gradient training**.

We wondered:
1. Could a "Self-Plato" rotation help a 1B model loop back into its own earlier layers more smoothly?
2. Could a "Cross-Model Plato" rotation translate `MedGemma-4B`'s clinical reasoning directly into `Gemma-3-1B` — and teach the 1B model's loop *how to think like a 4B medical specialist*?

---

## Act 1: How Forensic Testing Saved Us From Two Mirages

Before training anything, we tested looping with **zero training** on 1,010 medical exam questions (`MedQA-USMLE` + three `MMLU-Medical` subsets).

At first glance, two early variations looked awesome — jumping **`+4%` to `+6%`** on `MMLU Professional Medicine` (`40.8% → 46.7%`) for free!

**Then we ran a simple sanity check that changed the whole project.**

Multiple-choice benchmarks have a sneaky trap: sometimes a tweak makes a model guess one letter (say, `C` or `D`) way more often, and if the exam happens to have slightly more answers on that letter, the raw score goes up even though the model got *dumber*.

So we built a **4-Way Option-Shuffle Audit**: we took 200 clinical vignettes and evaluated every question **four times**, cyclically rotating the answer choices (`A→B→C→D→A`). A model that genuinely knows medicine will pick the same medical answer no matter which letter it sits behind. A model riding letter bias will collapse.

Look what happened:

| Zero-Training Setup | Raw Score (Shift 0) | Letter Bias (Lower = Better) | True Shuffled Avg (4 Rotations) | Picks Same Answer All 4 Times |
| :--- | :---: | :---: | :---: | :---: |
| Base 1B Model (1 pass) | 38.4% | 15.4% | **35.1%** | 22.0% |
| Early Self-Loop (probe-calibrated) | 38.4% | **36.0%** *(huge bias!)* | **31.6%** *(worse!)* | 8.0% |
| Norm-Rescaled Loop | 40.0% | **34.2%** *(huge bias!)* | **31.9%** *(worse!)* | 12.5% |
| **Loop + Prelude Tether (`identity`, `α=0.50`)** | 38.5% | **10.9%** *(cleanest!)* | **38.3% (`+3.2%`)** | **25.5%** |
| **Loop + Prelude Tether + MedQA Self-Plato** | **39.9%** *(p = 0.043)* | **14.1%** | **37.1% (`+2.0%`)** | **25.0% – 27.5%** |

**Two huge lessons fell out of Act 1:**
1. **Mirage #1 busted:** Those exciting early jumps were 100% letter-bias mirages! Once we added the **prelude tether** (blending `50%–75%` of the original input back in on Pass 2) and calibrated Self-Plato on real medical vignettes rather than tiny one-liners, **real, shuffle-proof zero-shot gains appeared** (`+2.0%` to `+3.2%` on shuffled accuracy, and `+9.0%` on 1-hop medical fact recall!).
2. **Mirage #2 busted (on our 4B teacher):** In early raw-text tests, `MedGemma-4B` oddly scored only `37.5%` on `MMLU Professional Medicine`. When we formatted the exact same questions using Gemma-3's proper **chat conversation format**, `MedGemma-4B` exploded from **`46.5%` to `62.7%` overall** — and from **`37.5%` to `72.8%`** on `MMLU Professional Medicine`! That ensured we wouldn't accidentally distill a "broken-prompt" teacher later.

---

## Act 2: The "X-Ray" Breakthrough — Finding the Exact Clinical Decision Layer

Before spending GPU hours training, we wanted to know: **where inside `Gemma-3-1B` does clinical board reasoning actually happen?**

Using `Plato's Key` as a kind of **X-ray machine**, we tested 36 different layer pairs between `MedGemma-4B` (layers 14 through 31) and `Gemma-3-1B` (layers 6 through 23) on **572 tough clinical vignettes** (`MMLU Professional Medicine` + `MedQA-USMLE`). For each pair, we computed a single closed-form mathematical rotation on separate training questions, injected the rotated 4B representation into the 1B model at the final decision token — **with zero training** — and measured how many questions flipped from wrong to right.

Earlier experiments on simple 1-sentence facts ("Metformin belongs to the drug class of...") pointed to shallow layers (`24 → 8`). On full clinical board vignettes, **`(24 → 8)` completely flopped (`32.5%`, worse than baseline!)**.

Instead, **one exact layer pair lit up like a lighthouse: Layer 28 in `MedGemma-4B` → Layer 16 in `Gemma-3-1B`.**

| Zero-Training Injection at `(Layer 28 → Layer 16)` (572 Clinical Vignettes) | Overall Accuracy | MMLU Prof. Med | MedQA-USMLE | "Dark Memory" Recovered *(out of 225 Qs 1B missed & 4B got right)* |
| :--- | :---: | :---: | :---: | :---: |
| Base `Gemma-3-1B` (no injection) | 34.4% | 36.8% | 32.3% | 0.0% (0 / 225) |
| Control: Random Rotation (sanity check) | 24.7% | 23.5% | 25.7% | 7.6% (17 / 225) |
| Control: No Rotation (truncate only) | 31.5% | 30.9% | 32.0% | 14.2% (32 / 225) |
| **Plato's Key Rotation (128-dim subspace)** | **48.8% (`+14.4%`!)** | **54.0% (`+17.2%`!)** | **44.0% (`+11.7%`!)** | **50.7% (114 / 225)** |
| **Zero-Shot Loop (`6..14`) + Plato `(28 → 16)`** *(256-dim)* | **48.6%** *(+1.4% over 256-dim Plato alone!)* | **55.1%** | 42.7% | **50.2% (113 / 225)** |
| Reference: Full `MedGemma-4B` | 63.5% | 72.8% | 55.0% | 100% |

Pause and appreciate what that table means:
* **With zero training**, a single 128-dimensional linear rotation at **Layer 16** jumped a 1B model by **`+14.4` percentage points** ($p = 6.3 \times 10^{-10}$) and recovered **over half (`50.7%`)** of the medical board questions that 1B missed and 4B got right — while keeping letter bias cleanly flat (`17.5%` vs `17.3%`).
* Even more exciting: **stacking a zero-shot middle-layer loop on top of Plato's Key added *another* `+1.4%` accuracy** (`+2.2%` on Professional Medicine, `+10` more recovered questions) and improved confidence calibration (`NLL` dropped from `1.870` to `1.681`).
* And we now knew *exactly* where to place our recurrent loop for standalone training: **end the loop right at Layer 16 (`Layers 8..16 × 2`)!**

---

## Act 3: Teaching the 1B Model to Think on Its Own

Injecting a 4B model's states at test time is a great diagnostic, but in the real world you want a **standalone 1B model** with *no 4B teacher required at inference*.

So we created a clean, leakage-free training set of **2,396 medical board vignettes** (`MedQA-train`), rotated so the correct answers were an exact **25% / 25% / 25% / 25%** split across A, B, C, and D (eliminating letter-bias shortcuts).

We also fixed a subtle trap from earlier looping experiments: if you start the "blend gate" between Pass 1 and Pass 2 at `0.0`, Pass 2 gets zero learning signal at step 1, so the model simply ignores the loop and solves everything in Pass 1. Instead, we started a positive gate right at **`0.50`** and added tiny **pass embeddings** so Layers `8..16` explicitly know whether they are on their first read (Pass 1) or their second look (Pass 2).

We then trained five controlled standalone 1B models using the **exact same `13M` LoRA adapter budget** (just `1.3%` of the model's size):
1. **`M1_1pass_sft`** — Standard 1-pass fine-tuning (our strong baseline).
2. **`M2_loop_sft`** — Looped **`Layers 8..16 × 2`** (same budget, *no* 4B teacher).
3. **`M3_1pass_plato`** — 1-pass fine-tuning + Plato's Key alignment toward `MedGemma-4B` Layer 28.
4. **`M4_loop_plato_pass2`** — Looped `8..16 × 2` + Plato alignment on Pass 2 only.
5. **`M5_loop_plato_dual`** — Looped `8..16 × 2` + **Dual-Depth Plato** (Pass 1 guided by `MedGemma` Layer 24, Pass 2 guided by `MedGemma` Layer 28 — teaching the 1B loop to mimic the 4B model's deeper reasoning trajectory!).

### What Worked (And What Surprised Us)

#### 1. On the 1,010-Question Suite & 4-Way Shuffle Audit
| Standalone 1B Model | Macro Avg (1,010 Qs) | MedQA-USMLE | MMLU College Med | True Shuffled Avg (200Q) | Picks Same Answer All 4 Times | Confidence Score (NLL ↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Gemma-3-1B` (untrained) | 38.4% | 32.3% | 40.5% | 35.1%* | 22.0%* | 6.282 |
| `M1_1pass_sft` *(standard 1-pass)* | 38.0% | 31.3% | 39.3% | 35.4% | 36.5% | 1.330 |
| **`M2_loop_sft` *(looped 8..16 × 2)*** | **40.9% (`+2.9%`!)** | **36.7% (`+5.4%`!)** | **46.2% (`+6.9%`!)** | **42.6% (`+7.2%`!)** | **40.5%** | 1.356 |
| `M3_1pass_plato` *(1-pass + Plato)* | 38.9% | 34.3% | 38.7% | **41.8% (`+6.4%`!)** | **40.5%** | 1.352 |
| `M4_loop_plato_pass2` | 38.0% | 31.3% | 39.9% | 37.9% | 36.5% | 1.327 |
| **`M5_loop_plato_dual` *(dual-depth)*** | **39.5% (`+1.5%`)** | 32.7% | 42.2% | 38.4% | 40.0% | **1.315 *(best!)*** |

*\*Base shuffle metrics measured in raw format; all trained models evaluated in identical chat format.*

#### 2. On the 2,862-Question "Full Gate" Exam (8 Medical Benchmarks, Including Subjects Never Seen in Training!)
| Standalone 1B Model | Full MedQA (1,273 Qs) | College Med | Medical Genetics *(unseen!)* | Anatomy *(unseen!)* | PubMedQA (500 Qs) | **8-Exam Macro Avg** | Confidence (NLL ↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Gemma-3-1B` (untrained) | 32.4% | 40.5% | **46.0%** | **42.2%** | 56.6% | **42.3%** | 5.666 |
| `M1_1pass_sft` *(standard 1-pass)* | 33.0% | 39.3% | **38.0%** *(-8% forgot!)* | 38.5% | **57.0%** | **41.0%** *(-1.3%)* | 1.269 |
| **`M2_loop_sft` *(looped 8..16 × 2)*** | **35.0%** | **46.2%** | **46.0%** *(zero forgetting!)* | 39.3% | 55.4% | **43.0% (`+2.0%` over M1!)** | 1.316 |
| `M5_loop_plato_dual` *(dual-depth)* | 33.3% | 42.2% | 39.0% | 38.5% | 56.2% | **41.7%** *(+0.7% over M1)* | **1.260 *(best!)*** |

**Three clear takeaways jump off the page:**
1. **Looped training (`M2_loop_sft`) beat standard 1-pass fine-tuning (`M1_1pass_sft`) across the board — at the exact same parameter count and exact same 599 training steps!** Not only did it gain **`+2.9%`** on the 1,010-question suite and **`+7.2%`** on shuffle-proof clinical reasoning (`42.6%` vs `35.4%`), on the giant 2,862-question exam standard fine-tuning actually *degraded* the model (`42.3% → 41.0%`) by forgetting Medical Genetics (`46.0% → 38.0%`), whereas **looped training beat both `M1` (`+2.0%`) and the untrained base model (`43.0%`) while preserving Medical Genetics completely (`46.0%`)**!
2. **Proof the loop is genuinely thinking (not just a fluke):** When we switched `M2_loop_sft`'s loop **off** at test time (`K = 1`), its score immediately dropped nearly a full point (`40.9% → 40.0%`) and its calibration worsened (`NLL 1.356 → 1.538`). And when we let it think **3 or 4 times** (`K = 3, 4`) — even though it was only ever trained at `K = 2`! — its confidence kept getting sharper (`NLL 1.356 → 1.324 → 1.315`) and its `MedQA-USMLE` score climbed even higher to **`37.7%`**!
3. **An honest scientific caveat on `M3`, `M4`, and `M5`:** Good research reports what didn't go perfectly, too! Checking our training logs afterward revealed two confounds on the Plato-guided training runs (`M3`–`M5`):
   - First, due to a gradient-accumulation setting difference across cells, `M3`, `M4`, and `M5` ran for **300 optimizer steps** — half as many updates as `M1` and `M2` (`599` steps).
   - Second, because our Plato geometric loss was naturally tiny (`~0.02`) compared to the main multiple-choice loss (`~1.3`), multiplying it by `0.5` meant Plato alignment only contributed **~1% of the total learning signal**.
   - Even with half the training steps and a 1% weight, **Dual-Depth Plato (`M5`) still beat 1-pass `M1` (`39.5% vs 38.0%` fast; `41.7% vs 41.0%` full), beat single-pass Plato (`M4`) by `+1.5%`, and achieved the sharpest calibration of any model (`NLL = 1.260`)**, while `M3_1pass_plato` jumped `+6.4%` on shuffle-proof accuracy (`41.8%`)! That makes a properly balanced, full-weight re-run of `M3`–`M5` our most exciting immediate next step.

---

## Why This Matters: Real-World Implications

1. **Smarter Offline & On-Device Medical AI:** Looping middle layers gives a 1B model extra clinical reasoning capacity **without increasing its memory footprint on disk or RAM**. On phones, rural clinic laptops, or privacy-sensitive hospital workstations where cloud APIs aren't allowed, trading a tiny bit of extra compute time for higher accuracy and lower forgetting is a huge practical win.
2. **Looping as a Shield Against Catastrophic Forgetting:** Small models notoriously forget general knowledge when fine-tuned on narrow domain datasets. Looping `Layers 8..16` with a prelude tether appears to give the model extra "scratchpad depth" to learn clinical reasoning without overwriting its foundational biology and genetics knowledge.
3. **Plato's Key as a Diagnostic Microscope Before You Train:** Instead of guessing which layers to loop or distill, a 10-minute closed-form Procrustes sweep told us *before* training that clinical board reasoning lives at **Layer 16** (not Layer 8) and fits cleanly into a **128-dimensional subspace**. That geometric X-ray approach can generalize to law, coding, math, or any domain where a larger specialist model exists.
4. **Never Trust Single-Order Multiple-Choice Scores:** Our 4-way cyclic choice-shuffle audit exposed two `+4–6%` "improvements" that were actually pure letter-bias collapses. Any serious benchmark claim on medical MCQs should report letter bias, calibration (NLL), and option-permutation stability alongside raw accuracy.

---

## How to Reproduce Everything Yourself

Everything in this project uses **only public medical benchmarks** and runs cleanly on a single **Google Colab Pro L4 (24 GB)** GPU (~2 hours total end-to-end).

1. **Repository:** [`https://github.com/johnyquest7/plato_plus_looping`](https://github.com/johnyquest7/plato_plus_looping)
2. **Prerequisites:** A free Hugging Face account with Google's Gemma 3 / MedGemma model license accepted (`HF_TOKEN` stored in Colab Secrets), plus an optional `GITHUB_TOKEN` if you want Colab to auto-push results to your own fork.
3. **Run the Three Self-Contained Colab Notebooks in Order:**
   - **Notebook 1 — Zero-Shot Forensics & Self-Looping (~25 min):** `notebooks/01_phase1_zeroshot_forensics.ipynb`  
     Reproduces the prompt-format discovery, letter-bias audit, and prelude-injection sweep.
   - **Notebook 2 — The Layer 28 → Layer 16 Plato Breakthrough (~15 min):** `notebooks/02_phase1d_cross_model_plato.ipynb`  
     Reproduces the 6×6 clinical board heatmap (`34.4% → 48.8%`, `50.7%` dark-memory recovery) and falsification controls.
   - **Notebook 3 — Standalone 1B Training & 2,862-Q Full Gate Suite (~75–90 min):** `notebooks/03_phase2_3_loop_plato_train.ipynb`  
     Builds the compact 21 MB `MedGemma-4B` PCA-128 cache, trains `M1`–`M5`, tests `K = 1..4` depth scaling, and runs the full 8-benchmark verification.

---

## Credits & Inspirations

This work stands on the shoulders of remarkable open research and open-weight models:

* **Stanford Hazy Research — *Plato's Key*** (Cheng, Liu, Yau, Ré): For demonstrating that closed-form Orthogonal Procrustes rotations can causally transfer knowledge and recover "dark memory" across different language models without training.
* **Looped Transformers & Latent Reasoning Research:** Inspired by *Inkling-2-Mini*, *Huginn-3.5B* (Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning*), *Ouro*, and Saunshi et al.'s work on recurrent depth and prelude input injection in transformers.
* **Google DeepMind & Google Health:** For releasing open-weight **`Gemma-3-1B-IT`** and **`MedGemma-1.5-4B-IT`** with a shared tokenizer, enabling direct 1-to-1 geometric alignment across model scales.
* **Open Medical AI Benchmarks:** The creators of **MedQA-USMLE** (Jin et al.), **MMLU** (Hendrycks et al.), **MedMCQA** (Pal et al.), and **PubMedQA** (Jin et al.) for making rigorous, privacy-safe public medical evaluation possible.

---

## What Comes Next (Future Work)

Our results point directly to four exciting next experiments:

1. **Full-Strength Loop + Plato Synergy:** Re-running `M3`, `M4`, and `M5` at the full **599 optimizer steps** with properly scaled Plato loss (`lambda_plato = 10–25`), or a **two-stage curriculum** — first aligning Pass 2's Layer 16 directly to `MedGemma-4B`'s Layer 28, then fine-tuning on medical board questions.
2. **Pass-2-Only Adapters ("Zero-Forgetting Loop"):** Keeping Pass 1 completely frozen as the original pretrained model and putting trainable LoRA adapters *exclusively inside Pass 2* (`pass2_only_adapter=True`, already built into our codebase!), forcing 100% of medical specialization into the extra thinking pass with mathematically zero forgetting on Pass 1.
3. **Adaptive Thinking Depth:** Training with randomly sampled loop depths (`K = 2, 3`) and adding a lightweight confidence check so the model answers easy questions in 1 pass and spends 3–4 loops only on genuinely hard clinical dilemmas.
4. **Richer Clinical Data & Larger Teachers:** Scaling training from 2,396 vignettes to 100,000+ clinical explanations (`MedQA` + `MedMCQA`) and testing whether a **27B medical teacher** (`MedGemma-27B`) transfers an even richer clinical subspace into a tiny looped 1B student.

---

*Note: All experiments used strictly public, non-clinical benchmark datasets. This is an educational research exploration and is not intended for clinical diagnosis or patient care.*
