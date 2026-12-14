import csv
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


AUDIT_PATH = Path("reports/data_download/dataset-audit.json")
MANIFEST_PATH = Path("data/data_manifest.csv")
SPLIT_DIR = Path("data/splits")
CONFIG_PATH = Path("configs/experiment_v1.yaml")
SUMMARY_PATH = SPLIT_DIR / "registered_split_summary.json"
EXPECTED = {"train": 525, "validation": 113, "test": 112}
SEEDS = (2026, 2027, 2028)


audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
if audit.get("status") != "dataset_integrity_pass":
    raise SystemExit("dataset integrity audit is not green")
if audit.get("image_count") != 3750 or audit.get("source_id_count") != 750:
    raise SystemExit("audited dataset counts do not match the registered design")

manifest_bytes = MANIFEST_PATH.read_bytes()
manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
with MANIFEST_PATH.open(encoding="utf-8-sig", newline="") as stream:
    manifest = list(csv.DictReader(stream))
source_ids = {int(row["source_id"]) for row in manifest}
if len(manifest) != 3750 or len(source_ids) != 750:
    raise SystemExit("final data manifest failed registration checks")
if any(int(row["license_id"]) in {3, 6} for row in manifest):
    raise SystemExit("a NoDerivs image is present in the final manifest")

split_summary = []
for seed in SEEDS:
    candidate_path = SPLIT_DIR / f"candidate_seed_{seed}.csv"
    with candidate_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 750 or {int(row["source_id"]) for row in rows} != source_ids:
        raise SystemExit(f"candidate seed {seed} does not match the audited dataset")
    counts = Counter(row["split"] for row in rows)
    if dict(counts) != EXPECTED:
        raise SystemExit(f"candidate seed {seed} has unexpected group counts: {dict(counts)}")
    for split_name in ("train", "validation"):
        prompt_counts = Counter(
            row["train_prompt_choice"] for row in rows if row["split"] == split_name
        )
        if set(prompt_counts) != {"short", "long"} or abs(
            prompt_counts["short"] - prompt_counts["long"]
        ) != 1:
            raise SystemExit(f"prompt choices are unbalanced in {split_name}, seed {seed}")
    if any(
        row["train_prompt_choice"] != "both"
        for row in rows
        if row["split"] == "test"
    ):
        raise SystemExit(f"test prompt strata missing for seed {seed}")

    final_rows = []
    for row in rows:
        final_rows.append(
            {
                "source_id": row["source_id"],
                "split": row["split"],
                "train_prompt_choice": row["train_prompt_choice"],
                "seed": row["seed"],
                "rng": row["rng"],
                "data_manifest_sha256": manifest_sha256,
                "status": "registered_experiment_v1",
            }
        )
    final_path = SPLIT_DIR / f"seed_{seed}.csv"
    with final_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=final_rows[0].keys())
        writer.writeheader()
        writer.writerows(final_rows)
    split_summary.append(
        {
            "seed": seed,
            "split_file": str(final_path),
            "source_group_counts": dict(counts),
            "data_manifest_sha256": manifest_sha256,
        }
    )

CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
config = '''title: "Bidirectional Cross-Pipeline Transfer in AI-Generated Image Detection: A Prompt-Stratified Study on COCOXGEN"
dataset:
  name: COCOXGEN
  repository_commit: be9511965170e6e1bccbcdf1c1a49c99f1a6098b
  data_manifest: data/data_manifest.csv
  data_root_environment_variable: COCOXGEN_DATA_DIR
  source_groups: 750
  images: 3750
  licenses_included: [1, 2, 4, 5]
  licenses_excluded: [3, 6]
  use_scope: noncommercial_course_research
  redistribution: "Do not publish COCO images or image derivatives"
splits:
  seeds: [2026, 2027, 2028]
  rng: numpy.PCG64
  train_validation_test_groups: [525, 113, 112]
  group_key: source_id
  cross_seed_test_overlap: allowed_and_audited
  cross_seed_summary_interpretation: descriptive_split_sensitivity_not_independent_replications
  realized_cross_seed_test_overlap_ids: {"2026_2027": 15, "2026_2028": 19, "2027_2028": 17}
  train_validation_prompt_selection: balanced_short_long_shared_across_pipelines
  test_prompt_strata: [short, long]
preprocessing:
  color: RGB
  source_normalization_width: 640
  source_normalization_height: 480
  model_input_width: 224
  model_input_height: 168
  stages: [original_to_640x480, 640x480_to_224x168]
  preserve_aspect_ratio: true
  interpolation: bilinear
  align_corners: false
  antialias: true
  normalization_mean: [0.485, 0.456, 0.406]
  normalization_std: [0.229, 0.224, 0.225]
model:
  backbone: torchvision.mobilenet_v3_small
  weights: IMAGENET1K_V1
  weights_sha256: 047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f
  backbone_trainable: false
  feature_dim: 576
classifier:
  pipeline: StandardScaler_then_LogisticRegression
  solver: lbfgs
  c_candidates: [0.01, 0.1, 1, 10]
  max_iter: 5000
  c_selection_metric: validation_balanced_accuracy_on_merged_source_pipeline_prompt_strata
  c_selection_tie_break: smallest_C
  test_probability_threshold: 0.5
  class_balance: one_real_to_one_generated_per_training_source_group
evaluation:
  train_test_matrix: [SDXL_to_SDXL, SDXL_to_Fooocus, Fooocus_to_Fooocus, Fooocus_to_SDXL]
  test_cohort_scope: "closed-set real-versus-generated classification on the COCOXGEN cohort"
  primary_metrics: [AUROC, balanced_accuracy]
  balanced_accuracy_threshold: 0.5
  prompt_stratification: [short, long]
  report_per_seed: true
  summary: mean_and_standard_deviation_across_three_seeds
  paired_bootstrap_unit: COCO_source_id
  paired_bootstrap_replicates: 2000
  paired_bootstrap_seed: 314159
compute:
  device: CPU
  torch_threads: 2
  paid_gpu_hours: 0
interpretation:
  scope: "the four COCOXGEN train/test pipeline conditions only"
  source_resolution_and_encoding_are_coupled_to_pipeline: true
  do_not_claim_open_world_or_general_unseen_generator_detection: true
integrity:
  data_manifest_sha256: ''' + manifest_sha256 + '''
  dataset_audit: reports/data_download/dataset-audit.json
  split_status: registered_experiment_v1
'''
CONFIG_PATH.write_text(config, encoding="utf-8")
SUMMARY_PATH.write_text(json.dumps(split_summary, indent=2), encoding="utf-8")
print(
    json.dumps(
        {
            "status": "experiment_v1_registered",
            "manifest_sha256": manifest_sha256,
            "split_files": [item["split_file"] for item in split_summary],
            "config": str(CONFIG_PATH),
            "training_or_testing_performed": False,
            "results_written": False,
        },
        indent=2,
    )
)
