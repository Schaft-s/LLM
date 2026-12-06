# RK2 eval summary: SFT vs DPO

Selected DPO run: **dpo_b01_lr5e-6**

Hypothesis (test, DPO beats SFT pairwise): **not confirmed**


## DPO runs (dev)

| run | beta | lr | general acc | drop vs base, pp | judge all | critical | win rate vs SFT | guard | RK1 rule vs base |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| dpo_b01_lr5e-6 | 0.1 | 5e-06 | 0.863 | -6.25 | 4.04 | 0.16 | 0.49 | True | False |
| dpo_b01_lr2e-5 | 0.1 | 2e-05 | 0.863 | -6.25 | 3.97 | 0.11 | 0.54 | True | False |
| dpo_b03_lr2e-5 | 0.3 | 2e-05 | 0.863 | -6.25 | 4.00 | 0.13 | 0.57 | True | False |

## dev

| variant | general acc | no invented exp | judge plant | judge garden | judge all | critical | factual_correctness | context_fit | practicality | calibrated_uncertainty | words | loop | list | question |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 0.800 | 1.00 | 6.67 | 6.78 | 6.72 | 0.01 | 1.67 | 1.95 | 1.89 | 1.22 | 228 | 0.00 | 0.61 | 0.01 |
| sft | 0.863 | 0.96 | 3.90 | 4.28 | 4.09 | 0.16 | 0.99 | 1.32 | 1.08 | 0.71 | 88 | 0.10 | 0.04 | 0.00 |
| dpo_b01_lr5e-6 | 0.863 | 0.96 | 3.90 | 4.17 | 4.04 | 0.16 | 0.99 | 1.25 | 1.11 | 0.68 | 89 | 0.13 | 0.04 | 0.00 |
| dpo_b01_lr2e-5 | 0.863 | 0.96 | 3.79 | 4.15 | 3.97 | 0.11 | 0.97 | 1.29 | 1.04 | 0.67 | 94 | 0.11 | 0.04 | 0.00 |
| dpo_b03_lr2e-5 | 0.863 | 0.96 | 3.79 | 4.20 | 4.00 | 0.13 | 0.99 | 1.30 | 1.05 | 0.66 | 95 | 0.14 | 0.06 | 0.00 |

## test

| variant | general acc | no invented exp | judge plant | judge garden | judge all | critical | factual_correctness | context_fit | practicality | calibrated_uncertainty | words | loop | list | question |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 0.819 | 1.00 | 6.64 | 6.92 | 6.78 | 0.01 | 1.76 | 1.96 | 1.90 | 1.16 | 252 | 0.00 | 0.75 | 0.01 |
| sft | 0.850 | 0.97 | 3.97 | 3.92 | 3.95 | 0.14 | 1.00 | 1.23 | 1.04 | 0.68 | 110 | 0.15 | 0.01 | 0.00 |
| dpo_b01_lr5e-6 | 0.856 | 0.99 | 3.97 | 4.03 | 4.00 | 0.15 | 1.01 | 1.22 | 1.09 | 0.68 | 102 | 0.13 | 0.03 | 0.00 |

## Pairwise (plant + garden, both orders)

| comparison | judge | W / T / L | win rate | 95% CI | sign p | first-pos rate | order consistency |
|---|---|---|---:|---|---:|---:|---:|
| dev: dpo_b01_lr2e-5 vs sft | gpt4omini | 26 / 34 / 19 | 0.544 | [0.462, 0.627] | 0.37 | 0.56 | 0.61 |
| dev: dpo_b03_lr2e-5 vs sft | gpt4omini | 28 / 34 / 17 | 0.570 | [0.487, 0.652] | 0.14 | 0.51 | 0.66 |
| dev: dpo_b01_lr5e-6 vs sft | gpt4omini | 13 / 52 / 14 | 0.494 | [0.430, 0.557] | 1 | 0.32 | 0.73 |
| dev: dpo_b01_lr5e-6 vs sft | gemini | 11 / 53 / 15 | 0.475 | [0.411, 0.538] | 0.56 | 0.16 | 0.82 |
| dev: dpo_b01_lr5e-6 vs base | gpt4omini | 0 / 1 / 78 | 0.006 | [0.000, 0.019] | 6.6e-24 | 0.51 | 0.99 |
| dev: dpo_b01_lr5e-6 vs base | gemini | 7 / 6 / 66 | 0.127 | [0.063, 0.196] | 3.8e-13 | 0.49 | 0.94 |
| test: dpo_b01_lr5e-6 vs sft | gpt4omini | 17 / 47 / 15 | 0.513 | [0.449, 0.582] | 0.86 | 0.42 | 0.66 |
| test: dpo_b01_lr5e-6 vs sft | gemini | 15 / 51 / 13 | 0.513 | [0.449, 0.582] | 0.85 | 0.18 | 0.84 |
| test: dpo_b01_lr5e-6 vs base | gpt4omini | 0 / 3 / 76 | 0.019 | [0.000, 0.044] | 2.6e-23 | 0.52 | 0.96 |
| test: dpo_b01_lr5e-6 vs base | gemini | 4 / 8 / 67 | 0.101 | [0.044, 0.165] | 8.7e-16 | 0.49 | 0.89 |
