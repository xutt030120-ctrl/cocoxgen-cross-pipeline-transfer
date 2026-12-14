import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def paired_metrics(real_scores, fake_scores, sampled_indices):
    scores = np.column_stack(
        (real_scores[sampled_indices], fake_scores[sampled_indices])
    ).reshape(-1)
    labels = np.tile(np.asarray([0, 1], dtype=np.int64), len(sampled_indices))
    predictions = (scores >= 0.5).astype(np.int64)
    return (
        roc_auc_score(labels, scores),
        balanced_accuracy_score(labels, predictions),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Bootstrap source-ID-paired cross-minus-same pipeline gaps."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("experiments/v1_protocol"),
        help="Directory containing predictions.csv and metrics_per_condition.csv.",
    )
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=271828)
    args = parser.parse_args()

    run_dir = args.run_dir
    predictions_path = run_dir / "predictions.csv"
    records = read_csv(predictions_path)
    grouped = defaultdict(dict)
    real_hashes = defaultdict(dict)

    for row in records:
        key = (
            int(row["seed"]),
            row["train_pipeline"],
            row["test_pipeline"],
            row["prompt_type"],
            int(row["source_id"]),
        )
        label = row["label"]
        if label in grouped[key]:
            raise SystemExit(f"duplicate prediction for {key} and {label}")
        grouped[key][label] = float(row["fake_probability"])
        if label == "real":
            real_hashes[key[:-1]][int(row["source_id"])] = row["input_sha256"]

    rng = np.random.Generator(np.random.PCG64(args.seed))
    output_rows = []

    for seed in (2026, 2027, 2028):
        for train_pipeline in ("sdxl", "fooocus"):
            cross_pipeline = "fooocus" if train_pipeline == "sdxl" else "sdxl"
            for prompt_type in ("short", "long"):
                same_key = (seed, train_pipeline, train_pipeline, prompt_type)
                cross_key = (seed, train_pipeline, cross_pipeline, prompt_type)
                same_ids = {
                    source_id
                    for key_seed, key_train, key_test, key_prompt, source_id in grouped
                    if (key_seed, key_train, key_test, key_prompt) == same_key
                }
                cross_ids = {
                    source_id
                    for key_seed, key_train, key_test, key_prompt, source_id in grouped
                    if (key_seed, key_train, key_test, key_prompt) == cross_key
                }
                if same_ids != cross_ids or len(same_ids) != 112:
                    raise SystemExit(
                        f"same/cross source IDs differ or count is not 112: {same_key}"
                    )

                source_ids = np.asarray(sorted(same_ids), dtype=np.int64)
                same_real = np.empty(len(source_ids), dtype=np.float64)
                same_fake = np.empty(len(source_ids), dtype=np.float64)
                cross_real = np.empty(len(source_ids), dtype=np.float64)
                cross_fake = np.empty(len(source_ids), dtype=np.float64)

                for index, source_id in enumerate(source_ids):
                    same_group = grouped[
                        (seed, train_pipeline, train_pipeline, prompt_type, int(source_id))
                    ]
                    cross_group = grouped[
                        (seed, train_pipeline, cross_pipeline, prompt_type, int(source_id))
                    ]
                    if set(same_group) != {"real", "fake"} or set(cross_group) != {"real", "fake"}:
                        raise SystemExit(f"missing real/fake prediction for source {source_id}")
                    same_real[index] = same_group["real"]
                    same_fake[index] = same_group["fake"]
                    cross_real[index] = cross_group["real"]
                    cross_fake[index] = cross_group["fake"]

                if not np.array_equal(same_real, cross_real):
                    raise SystemExit(
                        f"matched real-image scores differ for {same_key}"
                    )
                if real_hashes[same_key] != real_hashes[cross_key]:
                    raise SystemExit(
                        f"matched real-image hashes differ for {same_key}"
                    )

                all_indices = np.arange(len(source_ids))
                same_point = paired_metrics(same_real, same_fake, all_indices)
                cross_point = paired_metrics(cross_real, cross_fake, all_indices)
                same_auroc_draws = np.empty(args.replicates, dtype=np.float64)
                cross_auroc_draws = np.empty(args.replicates, dtype=np.float64)
                same_ba_draws = np.empty(args.replicates, dtype=np.float64)
                cross_ba_draws = np.empty(args.replicates, dtype=np.float64)

                for replicate in range(args.replicates):
                    sampled = rng.integers(0, len(source_ids), size=len(source_ids))
                    same_auroc_draws[replicate], same_ba_draws[replicate] = paired_metrics(
                        same_real, same_fake, sampled
                    )
                    cross_auroc_draws[replicate], cross_ba_draws[replicate] = paired_metrics(
                        cross_real, cross_fake, sampled
                    )

                auroc_differences = cross_auroc_draws - same_auroc_draws
                ba_differences = cross_ba_draws - same_ba_draws
                auroc_point_difference = cross_point[0] - same_point[0]
                ba_point_difference = cross_point[1] - same_point[1]
                output_rows.append(
                    {
                        "seed": seed,
                        "train_pipeline": train_pipeline,
                        "same_test_pipeline": train_pipeline,
                        "cross_test_pipeline": cross_pipeline,
                        "prompt_type": prompt_type,
                        "source_groups": len(source_ids),
                        "same_auroc": same_point[0],
                        "cross_auroc": cross_point[0],
                        "cross_minus_same_auroc": auroc_point_difference,
                        "auroc_ci_2_5": float(np.quantile(auroc_differences, 0.025)),
                        "auroc_ci_97_5": float(np.quantile(auroc_differences, 0.975)),
                        "same_balanced_accuracy": same_point[1],
                        "cross_balanced_accuracy": cross_point[1],
                        "cross_minus_same_balanced_accuracy": ba_point_difference,
                        "balanced_accuracy_ci_2_5": float(np.quantile(ba_differences, 0.025)),
                        "balanced_accuracy_ci_97_5": float(np.quantile(ba_differences, 0.975)),
                        "bootstrap_method": "paired_source_id_percentile",
                        "bootstrap_replicates": args.replicates,
                        "bootstrap_seed": args.seed,
                        "interval_scope": "conditional_on_fitted_models_and_seed_split",
                    }
                )

    output_path = run_dir / "cross_minus_same_paired_bootstrap.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0].keys()))
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"Wrote {len(output_rows)} paired contrasts to {output_path}")


if __name__ == "__main__":
    main()