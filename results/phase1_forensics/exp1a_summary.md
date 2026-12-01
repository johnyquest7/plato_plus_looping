# Phase 1A Forensics: Base 1B vs. Looped 1B vs. MedGemma-4B

| Run | medqa_usmle | mmlu_clinical_knowledge | mmlu_professional_medicine | mmlu_college_medicine | **Macro Avg** | NLL ↓ | Letter Bias ↓ | Δ Macro | W→R / R→W | McNemar p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_base_1b_raw` | 29.0% | 44.9% | 40.8% | 38.7% | **38.4%** | 1.981 | 15.4% | — | — | — |
| `02_base_1b_chat` | 32.3% | 44.2% | 36.8% | 40.5% | **38.4%** | 6.282 | 14.4% | +0.07 | +115 / -115 | 1.0000 |
| `03_loop_plato_probecal_b025_raw` | 27.0% | 44.5% | 45.2% | 37.0% | **38.4%** | 1.652 | 36.0% | +0.08 | +79 / -77 | 0.9362 |
| `04_loop_identity_b025_raw` | 31.0% | 46.8% | 34.9% | 38.2% | **37.7%** | 1.883 | 12.8% | -0.64 | +62 / -68 | 0.6612 |
| `05_medgemma_4b_raw` | 39.3% | 58.1% | 37.5% | 50.9% | **46.5%** | 1.438 | 32.0% | +8.09 | +237 / -159 | 0.0001 |
| `06_medgemma_4b_chat` | 55.0% | 64.2% | 72.8% | 59.0% | **62.7%** | 1.474 | 8.7% | +24.37 | +337 / -86 | 0.0000 |

## 200-Q 4-Way Cyclic Option-Permutation Audit

| Model / Run | Shift-0 Acc | Perm-Mean Acc | Majority-Vote Acc | Full Consistency (4/4) |
| :--- | :---: | :---: | :---: | :---: |
| `01_base_1b_raw` | 37.0% | 35.1% | 36.5% | 22.0% |
| `03_loop_plato_probecal_b025_raw` | 38.5% | 31.6% | 35.0% | 8.0% |
| `04_loop_identity_b025_raw` | 38.0% | **38.6%** | **38.5%** | **26.0%** |

## Key Phase 1A Findings
1. **Zero-shot Self-Procrustes (`probecal`, `b=0.25`) shift-0 jump on `mmlu_professional_medicine` (`40.8% -> 45.2%`) is a letter-bias artifact:** Letter bias spiked from `15.4% -> 36.0%`, permutation-mean accuracy dropped (`35.1% -> 31.6%`), and 4/4 semantic consistency collapsed (`22.0% -> 8.0%`).
2. **Zero-shot Identity looping (`layers 6..14 x2`, `b=0.25`) shows genuine permutation-invariant gain:** Letter bias dropped (`15.4% -> 12.8%`), gold NLL improved (`1.981 -> 1.883`), permutation-mean accuracy rose **`+3.5 pts`** (`35.1% -> 38.6%`), and 4/4 semantic consistency rose **`+4.0 pts`** (`22.0% -> 26.0%`).
3. **MedGemma-4B prompt format resolved:** Switching `google/medgemma-1.5-4b-it` from raw completion to Gemma-3 IT chat format jumped Macro Avg from **`46.5% -> 62.7%`** (`mmlu_professional_medicine`: `37.5% -> 72.8%`, letter bias `32.0% -> 8.7%`). Phase 3 teacher caching must use chat-formatted prompts.
