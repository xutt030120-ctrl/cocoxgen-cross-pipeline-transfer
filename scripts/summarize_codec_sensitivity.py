import csv
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PRIMARY = ROOT / "experiments" / "v1_protocol" / "metrics_per_condition.csv"
SENSITIVITY_ROOT = ROOT / "experiments" / "codec_sensitivity"
VARIANTS = (
    ("registered", ROOT / "experiments" / "v1_protocol" / "metrics_per_condition.csv"),
    ("png_roundtrip", SENSITIVITY_ROOT / "png_roundtrip" / "metrics_per_condition.csv"),
    ("jpeg_q95", SENSITIVITY_ROOT / "jpeg_q95" / "metrics_per_condition.csv"),
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def sample_sd(values):
    return statistics.stdev(values) if len(values) > 1 else 0.0


def main():
    condition_groups = defaultdict(list)
    for variant, path in VARIANTS:
        rows = read_csv(path)
        if len(rows) != 24:
            raise SystemExit(f"{variant} expected 24 metric rows, got {len(rows)}")
        for row in rows:
            key = (
                variant,
                row["train_pipeline"],
                row["test_pipeline"],
                row["prompt_type"],
            )
            condition_groups[key].append(row)

    condition_summary = []
    for key, rows in sorted(condition_groups.items()):
        variant, train_pipeline, test_pipeline, prompt_type = key
        auc_values = [float(row["auroc"]) for row in rows]
        ba_values = [float(row["balanced_accuracy"]) for row in rows]
        condition_summary.append(
            {
                "variant": variant,
                "train_pipeline": train_pipeline,
                "test_pipeline": test_pipeline,
                "prompt_type": prompt_type,
                "seed_count": len(rows),
                "auroc_mean": statistics.mean(auc_values),
                "auroc_sd_sample": sample_sd(auc_values),
                "balanced_accuracy_mean": statistics.mean(ba_values),
                "balanced_accuracy_sd_sample": sample_sd(ba_values),
            }
        )

    gap_summary = []
    for variant, path in VARIANTS:
        rows = read_csv(path)
        by_key = {
            (
                int(row["seed"]),
                row["train_pipeline"],
                row["test_pipeline"],
                row["prompt_type"],
            ): row
            for row in rows
        }
        for train_pipeline in ("sdxl", "fooocus"):
            cross_pipeline = "fooocus" if train_pipeline == "sdxl" else "sdxl"
            for prompt_type in ("short", "long"):
                auc_gaps = []
                ba_gaps = []
                for seed in (2026, 2027, 2028):
                    same = by_key[(seed, train_pipeline, train_pipeline, prompt_type)]
                    cross = by_key[(seed, train_pipeline, cross_pipeline, prompt_type)]
                    auc_gaps.append(float(cross["auroc"]) - float(same["auroc"]))
                    ba_gaps.append(
                        float(cross["balanced_accuracy"])
                        - float(same["balanced_accuracy"])
                    )
                gap_summary.append(
                    {
                        "variant": variant,
                        "train_pipeline": train_pipeline,
                        "same_test_pipeline": train_pipeline,
                        "cross_test_pipeline": cross_pipeline,
                        "prompt_type": prompt_type,
                        "seed_count": len(auc_gaps),
                        "auroc_cross_minus_same_mean": statistics.mean(auc_gaps),
                        "auroc_cross_minus_same_sd_sample": sample_sd(auc_gaps),
                        "balanced_accuracy_cross_minus_same_mean": statistics.mean(ba_gaps),
                        "balanced_accuracy_cross_minus_same_sd_sample": sample_sd(ba_gaps),
                    }
                )

    write_csv(
        SENSITIVITY_ROOT / "metrics_summary_by_condition.csv",
        condition_summary,
    )
    write_csv(
        SENSITIVITY_ROOT / "cross_minus_same_summary.csv",
        gap_summary,
    )
    print(
        "Wrote descriptive summaries for the registered pipeline and both codec "
        "round-trip sensitivities."
    )


if __name__ == "__main__":
    main()