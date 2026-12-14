import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


RUN_DIR = Path("experiments/v1_protocol")
PREDICTIONS_PATH = RUN_DIR / "predictions.csv"
METRICS_PATH = RUN_DIR / "metrics_per_condition.csv"
AUDIT_PATH = RUN_DIR / "result_audit.json"
SUMMARY_PATH = RUN_DIR / "summary_across_seeds.csv"
GAP_PATH = RUN_DIR / "cross_pipeline_gaps.csv"
BOOTSTRAP_PATH = RUN_DIR / "prompt_paired_bootstrap.csv"
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 314159
THRESHOLD = 0.5
CONFIG_PATH = Path("configs/experiment_v1.yaml")
MANIFEST_PATH = Path("data/data_manifest.csv")
SPLIT_DIR = Path("data/splits")
HYPERPARAMETERS_PATH = RUN_DIR / "selected_hyperparameters.csv"
RUN_SUMMARY_PATH = RUN_DIR / "run_summary.json"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


predictions = read_csv(PREDICTIONS_PATH)
saved_metrics = read_csv(METRICS_PATH)
if len(predictions) != 5376 or len(saved_metrics) != 24:
    raise SystemExit("unexpected prediction or metric row count")
run_summary = json.loads(RUN_SUMMARY_PATH.read_text(encoding="utf-8"))
config_sha256 = hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()
manifest_sha256 = hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()
if run_summary["config_sha256"] != config_sha256:
    raise SystemExit("run summary config hash is stale")
if run_summary["data_manifest_sha256"] != manifest_sha256:
    raise SystemExit("run summary data manifest hash is stale")
if len(read_csv(HYPERPARAMETERS_PATH)) != 6:
    raise SystemExit("expected six saved model-selection records")

manifest_by_key = {}
for row in read_csv(MANIFEST_PATH):
    key = (int(row["source_id"]), row["label"], row["pipeline"], row["prompt_type"])
    manifest_by_key[key] = row
split_by_seed = {}
split_hashes = {}
for seed in (2026, 2027, 2028):
    split_path = SPLIT_DIR / f"seed_{seed}.csv"
    split_rows = read_csv(split_path)
    split_by_seed[seed] = {
        int(row["source_id"]): row["split"] for row in split_rows
    }
    split_hashes[seed] = hashlib.sha256(split_path.read_bytes()).hexdigest()

grouped = defaultdict(list)
for row in predictions:
    if row["config_sha256"] != config_sha256 or row["data_manifest_sha256"] != manifest_sha256:
        raise SystemExit("prediction row carries stale config or manifest hash")
    seed = int(row["seed"])
    source_id = int(row["source_id"])
    if row["split_sha256"] != split_hashes[seed]:
        raise SystemExit("prediction row carries stale split hash")
    if split_by_seed[seed].get(source_id) != "test":
        raise SystemExit("prediction source ID is not in the registered test split")
    if not math.isfinite(float(row["fake_probability"])) or not 0 <= float(row["fake_probability"]) <= 1:
        raise SystemExit("invalid fake probability")
    if row["label"] == "real":
        manifest_key = (source_id, "real", "coco", "none")
    else:
        manifest_key = (source_id, "fake", row["test_pipeline"], row["prompt_type"])
    if manifest_key not in manifest_by_key:
        raise SystemExit("prediction sample key absent from data manifest")
    if row["input_sha256"] != manifest_by_key[manifest_key]["sha256"]:
        raise SystemExit("prediction input hash does not match the data manifest")
    key = (
        seed,
        row["train_pipeline"],
        row["test_pipeline"],
        row["prompt_type"],
    )
    grouped[key].append(row)

saved_by_key = {
    (
        int(row["seed"]),
        row["train_pipeline"],
        row["test_pipeline"],
        row["prompt_type"],
    ): row
    for row in saved_metrics
}

recomputed = {}
for key, rows in grouped.items():
    labels = np.asarray([int(row["true_label"]) for row in rows], dtype=np.int64)
    predicted = np.asarray([int(row["predicted_label"]) for row in rows], dtype=np.int64)
    scores = np.asarray([float(row["fake_probability"]) for row in rows], dtype=np.float64)
    thresholds = {float(row["threshold"]) for row in rows}
    if len(thresholds) != 1:
        raise SystemExit(f"inconsistent decision thresholds: {key}")
    expected_predictions = (scores >= thresholds.pop()).astype(np.int64)
    if not np.array_equal(predicted, expected_predictions):
        raise SystemExit(f"stored predicted labels do not match probabilities/threshold: {key}")
    source_ids = {int(row["source_id"]) for row in rows}
    counts = Counter(row["label"] for row in rows)
    if len(rows) != 224 or len(source_ids) != 112 or counts != {"real": 112, "fake": 112}:
        raise SystemExit(f"test condition has incorrect samples: {key}")
    if not np.array_equal(predicted, (scores >= THRESHOLD).astype(np.int64)):
        raise SystemExit(f"predicted labels disagree with fixed threshold: {key}")
    auc = roc_auc_score(labels, scores)
    ba = balanced_accuracy_score(labels, predicted)
    if key not in saved_by_key:
        raise SystemExit(f"prediction condition missing in metrics file: {key}")
    saved = saved_by_key[key]
    if abs(auc - float(saved["auroc"])) > 1e-12:
        raise SystemExit(f"AUROC does not reproduce from predictions: {key}")
    if abs(ba - float(saved["balanced_accuracy"])) > 1e-12:
        raise SystemExit(f"balanced accuracy does not reproduce from predictions: {key}")
    recomputed[key] = {"auroc": auc, "balanced_accuracy": ba, "source_ids": source_ids}

summary_rows = []
for train_pipeline in ("sdxl", "fooocus"):
    for test_pipeline in ("sdxl", "fooocus"):
        for prompt_type in ("short", "long"):
            keys = [
                (seed, train_pipeline, test_pipeline, prompt_type)
                for seed in (2026, 2027, 2028)
            ]
            auc_values = np.asarray([recomputed[key]["auroc"] for key in keys])
            ba_values = np.asarray([recomputed[key]["balanced_accuracy"] for key in keys])
            summary_rows.append(
                {
                    "train_pipeline": train_pipeline,
                    "test_pipeline": test_pipeline,
                    "prompt_type": prompt_type,
                    "seed_count": len(keys),
                    "auroc_mean": float(auc_values.mean()),
                    "auroc_sd_sample": float(auc_values.std(ddof=1)),
                    "balanced_accuracy_mean": float(ba_values.mean()),
                    "balanced_accuracy_sd_sample": float(ba_values.std(ddof=1)),
                }
            )
write_csv(SUMMARY_PATH, summary_rows)

gap_rows = []
for train_pipeline in ("sdxl", "fooocus"):
    cross_pipeline = "fooocus" if train_pipeline == "sdxl" else "sdxl"
    for prompt_type in ("short", "long"):
        for seed in (2026, 2027, 2028):
            same = recomputed[(seed, train_pipeline, train_pipeline, prompt_type)]
            cross = recomputed[(seed, train_pipeline, cross_pipeline, prompt_type)]
            gap_rows.append(
                {
                    "seed": seed,
                    "train_pipeline": train_pipeline,
                    "prompt_type": prompt_type,
                    "same_pipeline_auroc": same["auroc"],
                    "cross_pipeline_auroc": cross["auroc"],
                    "cross_minus_same_auroc": cross["auroc"] - same["auroc"],
                    "same_pipeline_balanced_accuracy": same["balanced_accuracy"],
                    "cross_pipeline_balanced_accuracy": cross["balanced_accuracy"],
                    "cross_minus_same_balanced_accuracy": cross["balanced_accuracy"] - same["balanced_accuracy"],
                }
            )
write_csv(GAP_PATH, gap_rows)

rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
bootstrap_rows = []
for seed in (2026, 2027, 2028):
    for train_pipeline in ("sdxl", "fooocus"):
        for test_pipeline in ("sdxl", "fooocus"):
            short_key = (seed, train_pipeline, test_pipeline, "short")
            long_key = (seed, train_pipeline, test_pipeline, "long")
            short_rows = defaultdict(dict)
            long_rows = defaultdict(dict)
            for row in grouped[short_key]:
                short_rows[int(row["source_id"])][row["label"]] = row
            for row in grouped[long_key]:
                long_rows[int(row["source_id"])][row["label"]] = row
            source_ids = sorted(short_rows)
            if source_ids != sorted(long_rows):
                raise SystemExit(f"prompt strata use different source IDs: {short_key}")
            auc_differences = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
            ba_differences = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
            for replicate in range(BOOTSTRAP_REPLICATES):
                sampled_ids = rng.choice(source_ids, size=len(source_ids), replace=True)
                prompt_metrics = {}
                for prompt_name, by_source in (("short", short_rows), ("long", long_rows)):
                    labels = []
                    scores = []
                    for source_id in sampled_ids:
                        for label_name in ("real", "fake"):
                            row = by_source[int(source_id)][label_name]
                            labels.append(int(row["true_label"]))
                            scores.append(float(row["fake_probability"]))
                    labels = np.asarray(labels, dtype=np.int64)
                    scores = np.asarray(scores, dtype=np.float64)
                    prompt_metrics[prompt_name] = (
                        roc_auc_score(labels, scores),
                        balanced_accuracy_score(labels, (scores >= THRESHOLD).astype(np.int64)),
                    )
                auc_differences[replicate] = prompt_metrics["long"][0] - prompt_metrics["short"][0]
                ba_differences[replicate] = prompt_metrics["long"][1] - prompt_metrics["short"][1]

            point_short = recomputed[short_key]
            point_long = recomputed[long_key]
            bootstrap_rows.append(
                {
                    "seed": seed,
                    "train_pipeline": train_pipeline,
                    "test_pipeline": test_pipeline,
                    "contrast": "long_minus_short",
                    "bootstrap_unit": "COCO_source_id",
                    "replicates": BOOTSTRAP_REPLICATES,
                    "bootstrap_rng": "numpy.PCG64",
                    "bootstrap_seed": BOOTSTRAP_SEED,
                    "auroc_short": point_short["auroc"],
                    "auroc_long": point_long["auroc"],
                    "auroc_difference": point_long["auroc"] - point_short["auroc"],
                    "auroc_ci_2_5": float(np.quantile(auc_differences, 0.025)),
                    "auroc_ci_97_5": float(np.quantile(auc_differences, 0.975)),
                    "balanced_accuracy_short": point_short["balanced_accuracy"],
                    "balanced_accuracy_long": point_long["balanced_accuracy"],
                    "balanced_accuracy_difference": point_long["balanced_accuracy"] - point_short["balanced_accuracy"],
                    "balanced_accuracy_ci_2_5": float(np.quantile(ba_differences, 0.025)),
                    "balanced_accuracy_ci_97_5": float(np.quantile(ba_differences, 0.975)),
                }
            )
write_csv(BOOTSTRAP_PATH, bootstrap_rows)

audit = {
    "status": "prediction_audit_pass",
    "prediction_rows": len(predictions),
    "metric_rows": len(saved_metrics),
    "conditions_recomputed": len(recomputed),
    "all_metrics_reproduce_from_predictions": True,
    "samples_per_condition": 224,
    "source_groups_per_condition": 112,
    "threshold_labels_reproduced_from_scores": True,
    "cross_seed_test_overlap": {},
    "config_sha256_verified": True,
    "data_manifest_sha256_verified": True,
    "split_sha256_verified": True,
    "input_sha256_verified": True,
    "bootstrap_contrasts": len(bootstrap_rows),
    "bootstrap_replicates_each": BOOTSTRAP_REPLICATES,
    "outputs": [str(SUMMARY_PATH), str(GAP_PATH), str(BOOTSTRAP_PATH)],
}
seed_test_sets = {}
for seed in (2026, 2027, 2028):
    with (Path("data/splits") / f"seed_{seed}.csv").open(encoding="utf-8-sig", newline="") as stream:
        split_rows = list(csv.DictReader(stream))
    seed_test_sets[seed] = {int(row["source_id"]) for row in split_rows if row["split"] == "test"}
for first, second in ((2026, 2027), (2026, 2028), (2027, 2028)):
    audit["cross_seed_test_overlap"][f"{first}_{second}"] = len(
        seed_test_sets[first] & seed_test_sets[second]
    )
AUDIT_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")
print(json.dumps(audit, indent=2))
