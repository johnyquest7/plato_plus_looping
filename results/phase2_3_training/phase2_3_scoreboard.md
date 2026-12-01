# Phase 2 & 3 Controlled Scoreboard (Standalone 1B Student, `chat` Format, 1,010 Qs)

| Run | MedQA | MMLU Clin. | MMLU Prof. | MMLU Coll. | **Macro Avg** | NLL ↓ | Bias ↓ | Perm-Mean ↑ | Dark-Mem Rec. ↑ | K=1 → K=2 Δ | Gate | vs M1 McNemar p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M1_1pass_sft` | 31.3% | 42.6% | 38.6% | 39.3% | **38.0%** | 1.330 | 10.8% | 35.4% | 24.0% (54/225) | — | — | — |
| `M2_loop_sft` | 36.7% | 42.6% | 38.2% | 46.2% | **40.9%** | 1.356 | 15.1% | 42.6% | 26.2% (59/225) | +0.91 | 0.50 | 0.0910 (+132/-105) |
