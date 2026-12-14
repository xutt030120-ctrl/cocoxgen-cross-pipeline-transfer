import csv
import json
import statistics
from pathlib import Path

root = Path('experiments/v1_protocol')

def load_csv(name):
    with (root / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

summary = load_csv('summary_across_seeds.csv')
gaps = load_csv('cross_pipeline_gaps.csv')
boot = load_csv('prompt_paired_bootstrap.csv')
audit = json.loads((root / 'result_audit.json').read_text(encoding='utf-8'))
if audit.get('status') != 'prediction_audit_pass':
    raise SystemExit('result audit is not green')

lines = [
    '# Experimental Results Summary',
    '',
    '**Run**: `experiments/v1_protocol/`  ',
    '**Data**: 750 source groups and 3,750 images. Each test condition contains 112 real and 112 generated images.  ',
    '**Protocol**: three registered source-ID splits, two training pipelines, two test pipelines, and short/long prompt strata.  ',
    '**Audit**: all 24 metric rows reproduce from saved predictions, with config, manifest, split, input, and threshold checks.',
    '',
    '## Mean and Sample Standard Deviation Across Splits',
    '',
    'The test sets overlap across seeds by 15, 19, and 17 source IDs for the three seed pairs. These summaries describe split sensitivity and do not represent independent test replications.',
    '',
    '| Train → Test | Prompt | AUROC (mean ± SD) | Balanced accuracy (mean ± SD) |',
    '|---|---|---:|---:|',
]
for row in summary:
    lines.append(f"| {row['train_pipeline']} → {row['test_pipeline']} | {row['prompt_type']} | {float(row['auroc_mean']):.3f} ± {float(row['auroc_sd_sample']):.3f} | {float(row['balanced_accuracy_mean']):.3f} ± {float(row['balanced_accuracy_sd_sample']):.3f} |")

lines += [
    '',
    '## Cross-Pipeline Minus Same-Pipeline Performance',
    '',
    'Negative values indicate a lower score on the other pipeline than on the matching-pipeline control for the same training pipeline, prompt stratum, and seed.',
    '',
    '| Training pipeline | Prompt | AUROC difference (mean ± SD) | Balanced accuracy difference (mean ± SD) |',
    '|---|---|---:|---:|',
]
for train in ('sdxl', 'fooocus'):
    for prompt in ('short', 'long'):
        selected = [r for r in gaps if r['train_pipeline'] == train and r['prompt_type'] == prompt]
        auc = [float(r['cross_minus_same_auroc']) for r in selected]
        ba = [float(r['cross_minus_same_balanced_accuracy']) for r in selected]
        lines.append(f'| {train} | {prompt} | {statistics.mean(auc):.3f} ± {statistics.stdev(auc):.3f} | {statistics.mean(ba):.3f} ± {statistics.stdev(ba):.3f} |')

lines += [
    '',
    '## Paired Long-Minus-Short Prompt Contrasts',
    '',
    'Intervals use 2,000 paired bootstrap resamples of COCO source IDs within each split and evaluation condition. They do not pool overlapping splits.',
    '',
    '| Seed | Train → Test | AUROC difference [95% CI] | Balanced accuracy difference [95% CI] |',
    '|---:|---|---:|---:|',
]
for row in boot:
    lines.append(f"| {row['seed']} | {row['train_pipeline']} → {row['test_pipeline']} | {float(row['auroc_difference']):.3f} [{float(row['auroc_ci_2_5']):.3f}, {float(row['auroc_ci_97_5']):.3f}] | {float(row['balanced_accuracy_difference']):.3f} [{float(row['balanced_accuracy_ci_2_5']):.3f}, {float(row['balanced_accuracy_ci_97_5']):.3f}] |")

lines += [
    '',
    '## Interpretation Limits',
    '',
    '- This is closed-set real-versus-generated classification on this COCOXGEN cohort and its two named generation pipelines.',
    '- COCO and Fooocus images are 640×480, while SDXL images are 1152×864. Fooocus images are PNG, while COCO and SDXL images are JPEG. Two-stage resizing standardizes input dimensions but cannot remove all sampling-history or compression traces.',
    '- Short and long prompts differ in wording, content, and construction. Their contrast is not a causal effect of word count alone.',
    '- The results do not establish open-world discovery or generalization to unseen generator architectures.',
    '- The direct-to-224×168 run and intermediate duplicate-header outputs are archived in `experiments/protocol_deviation/` and excluded from this summary.',
    '',
    'All numeric entries are generated from the final run CSV files.',
]
output = Path('reports/RESULTS_SUMMARY.md')
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text('\n'.join(lines) + '\n', encoding='utf-8')
print(output)
