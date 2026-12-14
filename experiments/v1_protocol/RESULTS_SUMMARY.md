# Experimental Results Summary

**Run**: `experiments/v1_protocol/`  
**Data**: 750 source groups and 3,750 images. Each test condition contains 112 real and 112 generated images.  
**Protocol**: three pre-specified source-ID splits, two training pipelines, two test pipelines, and short/long prompt strata.  
**Audit**: all 24 metric rows reproduce from saved predictions, with config, manifest, split, input, and threshold checks.

## Mean and Sample Standard Deviation Across Splits

The test sets overlap across seeds by 15, 19, and 17 source IDs for the three seed pairs. These summaries describe split sensitivity and do not represent independent test replications.

| Train → Test | Prompt | AUROC (mean ± SD) | Balanced accuracy (mean ± SD) |
|---|---|---:|---:|
| sdxl → sdxl | short | 0.977 ± 0.004 | 0.911 ± 0.004 |
| sdxl → sdxl | long | 0.945 ± 0.020 | 0.866 ± 0.025 |
| sdxl → fooocus | short | 0.906 ± 0.005 | 0.799 ± 0.020 |
| sdxl → fooocus | long | 0.865 ± 0.007 | 0.757 ± 0.003 |
| fooocus → sdxl | short | 0.937 ± 0.011 | 0.860 ± 0.007 |
| fooocus → sdxl | long | 0.889 ± 0.017 | 0.798 ± 0.011 |
| fooocus → fooocus | short | 0.980 ± 0.007 | 0.932 ± 0.003 |
| fooocus → fooocus | long | 0.936 ± 0.017 | 0.862 ± 0.016 |

## Cross-Pipeline Minus Same-Pipeline Performance

Negative values indicate a lower score on the other pipeline than on the matching-pipeline control for the same training pipeline, prompt stratum, and seed.

| Training pipeline | Prompt | AUROC difference (mean ± SD) | Balanced accuracy difference (mean ± SD) |
|---|---|---:|---:|
| sdxl | short | -0.071 ± 0.001 | -0.112 ± 0.019 |
| sdxl | long | -0.080 ± 0.025 | -0.109 ± 0.027 |
| fooocus | short | -0.043 ± 0.004 | -0.071 ± 0.004 |
| fooocus | long | -0.046 ± 0.019 | -0.064 ± 0.025 |

## Paired Long-Minus-Short Prompt Contrasts

Intervals use 2,000 paired bootstrap resamples of COCO source IDs within each split and evaluation condition. They do not pool overlapping splits.

| Seed | Train → Test | AUROC difference [95% CI] | Balanced accuracy difference [95% CI] |
|---:|---|---:|---:|
| 2026 | sdxl → sdxl | -0.042 [-0.068, -0.019] | -0.067 [-0.107, -0.027] |
| 2026 | sdxl → fooocus | -0.027 [-0.058, 0.010] | -0.022 [-0.076, 0.040] |
| 2026 | fooocus → sdxl | -0.058 [-0.096, -0.024] | -0.067 [-0.125, -0.013] |
| 2026 | fooocus → fooocus | -0.041 [-0.068, -0.016] | -0.062 [-0.098, -0.031] |
| 2027 | sdxl → sdxl | -0.012 [-0.029, 0.003] | -0.027 [-0.067, 0.009] |
| 2027 | sdxl → fooocus | -0.047 [-0.086, -0.005] | -0.040 [-0.103, 0.022] |
| 2027 | fooocus → sdxl | -0.046 [-0.081, -0.013] | -0.067 [-0.121, -0.013] |
| 2027 | fooocus → fooocus | -0.035 [-0.059, -0.016] | -0.058 [-0.094, -0.022] |
| 2028 | sdxl → sdxl | -0.041 [-0.074, -0.008] | -0.040 [-0.076, -0.009] |
| 2028 | sdxl → fooocus | -0.048 [-0.084, -0.012] | -0.062 [-0.125, -0.004] |
| 2028 | fooocus → sdxl | -0.039 [-0.073, -0.004] | -0.054 [-0.112, 0.004] |
| 2028 | fooocus → fooocus | -0.056 [-0.084, -0.032] | -0.089 [-0.134, -0.049] |

## Paired Cross-Pipeline Gaps

The cross-minus-same intervals use the same 2,000 source-ID bootstrap draws for a transfer condition and its same-pipeline control. They are conditional on the fitted models and each split. Eleven of twelve intervals exclude zero for each metric; the long-prompt Fooocus-to-SDXL condition for seed 2028 includes zero.

The machine-readable values are in `cross_minus_same_paired_bootstrap.csv`.

## Prompt-Overlap Audit and Codec Sensitivity

The filtered manifest has 78 distinct short-prompt strings and 750 distinct long-prompt strings. The short-prompt test groups with a string seen in the corresponding training groups are 104/112, 101/112, and 108/112 for seeds 2026, 2027, and 2028. The classifier receives images only, so this is an audit of prompt-linked visual content rather than proof of text memorization.

The PNG round-trip and JPEG-Q95 round-trip variants keep the mean cross-minus-same AUROC gaps close to the primary run. The intermediate round-trip does not remove original codec or resolution history. The summary is in `experiments/codec_sensitivity/cross_minus_same_summary.csv`.

## Interpretation Limits

- This is closed-set real-versus-generated classification on this COCOXGEN cohort and its two named generation pipelines.
- COCO and Fooocus images are 640×480, while SDXL images are 1152×864. Fooocus images are PNG, while COCO and SDXL images are JPEG. Two-stage resizing standardizes input dimensions but cannot remove all sampling-history or compression traces.
- Short and long prompts differ in wording, content, and construction. Their contrast is not a causal effect of word count alone.
- The results do not establish open-world discovery or generalization to unseen generator architectures.
- The direct-to-224×168 run and intermediate duplicate-header outputs are archived in `experiments/protocol_deviation/` and excluded from this summary.

All numeric entries are generated from the final run CSV files.
