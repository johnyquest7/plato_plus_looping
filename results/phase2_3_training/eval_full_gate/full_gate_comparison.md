# Full Gate Medical Knowledge Suite (2,862 Qs: Full MedQA + 6 MMLU-Med + PubMedQA)

| Run | medqa_usmle | mmlu_clinical_knowledge | mmlu_professional_medicine | mmlu_college_medicine | mmlu_anatomy | mmlu_medical_genetics | mmlu_college_biology | pubmedqa | **Macro Avg** | NLL ↓ | Letter Bias ↓ | Δ Macro | W→R / R→W | McNemar p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `00_base_1b_chat` | 32.4% | 44.2% | 36.8% | 40.5% | 42.2% | 46.0% | 39.6% | 56.6% | **42.3%** | 5.666 | 16.2% | — | — | — |
| `M1_1pass_sft` | 33.0% | 42.6% | 38.6% | 39.3% | 38.5% | 38.0% | 41.0% | 57.0% | **41.0%** | 1.269 | 14.5% | -1.27 | +354 / -357 | 0.9402 |
| `M2_loop_sft` | 35.0% | 42.6% | 38.2% | 46.2% | 39.3% | 46.0% | 41.0% | 55.4% | **43.0%** | 1.316 | 16.3% | +0.69 | +349 / -314 | 0.1866 |
| `M5_loop_plato_dual` | 33.3% | 46.0% | 37.1% | 42.2% | 38.5% | 39.0% | 41.0% | 56.2% | **41.7%** | 1.260 | 15.9% | -0.61 | +292 / -284 | 0.7706 |
