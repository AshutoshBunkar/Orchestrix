# Orchestrix routing predictions

2026-12-13T19:22:40Z

The local evaluators scored 64 prompts (32 MT-Bench and 32 MMLU samples).

These are model predictions and relative cost weights. No answers were generated. For measured generation and cache results, see [live benchmarking](../README.md#live-benchmark).

## All prompts

| Strategy | Predicted quality | Predicted tokens | Relative cost | Quality vs GPT-4 |
| --- | ---: | ---: | ---: | ---: |
| balanced | 7.958 | 219.2 | 0.545 | 101.19% |
| best_quality | 7.965 | 213.6 | 0.632 | 101.29% |
| cost_optimized | 7.85 | 206.9 | 0.23 | 99.82% |
| instruction_focused | 7.962 | 215.8 | 0.62 | 101.24% |

## MT-Bench

| Strategy | Predicted quality | Predicted tokens | Relative cost | Quality vs GPT-4 |
| --- | ---: | ---: | ---: | ---: |
| balanced | 7.871 | 208.3 | 0.555 | 100.95% |
| best_quality | 7.878 | 201.8 | 0.655 | 101.03% |
| cost_optimized | 7.764 | 208.3 | 0.225 | 99.58% |
| instruction_focused | 7.875 | 203.5 | 0.655 | 101.01% |

## MMLU

| Strategy | Predicted quality | Predicted tokens | Relative cost | Quality vs GPT-4 |
| --- | ---: | ---: | ---: | ---: |
| balanced | 8.044 | 230.1 | 0.534 | 101.42% |
| best_quality | 8.053 | 225.3 | 0.609 | 101.54% |
| cost_optimized | 7.936 | 205.6 | 0.236 | 100.06% |
| instruction_focused | 8.049 | 228.1 | 0.584 | 101.48% |

## Model selections

| Strategy | Candidate | Count |
| --- | --- | ---: |
| balanced | gpt_3.5_turbo | 33 |
| balanced | gpt_4 | 25 |
| balanced | vicuna_33b | 3 |
| balanced | wizardlm_13b | 2 |
| balanced | wizardlm_70b | 1 |
| best_quality | gpt_3.5_turbo | 26 |
| best_quality | gpt_4 | 32 |
| best_quality | vicuna_33b | 3 |
| best_quality | wizardlm_13b | 2 |
| best_quality | wizardlm_70b | 1 |
| cost_optimized | gpt_3.5_turbo | 61 |
| cost_optimized | gpt_4 | 2 |
| cost_optimized | vicuna_33b | 1 |
| instruction_focused | gpt_3.5_turbo | 27 |
| instruction_focused | gpt_4 | 31 |
| instruction_focused | vicuna_33b | 3 |
| instruction_focused | wizardlm_13b | 2 |
| instruction_focused | wizardlm_70b | 1 |

See [raw predictions](../app/benchmark_results.json) for each query and baseline.
