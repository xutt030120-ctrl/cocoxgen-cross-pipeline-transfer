import csv
from collections import defaultdict
from pathlib import Path

from sklearn.metrics import balanced_accuracy_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "data_manifest.csv"
SPLIT_DIR = ROOT / "data" / "splits"
PREDICTIONS_PATH = ROOT / "experiments" / "v1_protocol" / "predictions.csv"
OUTPUT_DIR = ROOT / "experiments" / "v1_protocol"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    manifest = read_csv(MANIFEST_PATH)
    short_prompt_by_id = {}
    long_prompt_by_id = {}

    for row in manifest:
        if row["label"] != "fake" or row["pipeline"] != "sdxl":
            continue
        source_id = int(row["source_id"])
        prompt = row["prompt_text"].strip()
        target = short_prompt_by_id if row["prompt_type"] == "short" else long_prompt_by_id
        target[source_id] = prompt

    if set(short_prompt_by_id) != set(long_prompt_by_id):
        raise SystemExit("prompt manifest has unmatched source IDs")
    source_ids = set(short_prompt_by_id)
    short_unique = len(set(short_prompt_by_id.values()))
    long_unique = len(set(long_prompt_by_id.values()))

    prompt_rows = []
    prompt_status_by_seed = {}
    for seed in (2026, 2027, 2028):
        split_rows = read_csv(SPLIT_DIR / f"seed_{seed}.csv")
        split_by_id = {int(row["source_id"]): row for row in split_rows}
        train_short_ids = {
            source_id
            for source_id, row in split_by_id.items()
            if row["split"] == "train" and row["train_prompt_choice"] == "short"
        }
        test_ids = {
            source_id
            for source_id, row in split_by_id.items()
            if row["split"] == "test"
        }
        train_short_texts = {short_prompt_by_id[source_id] for source_id in train_short_ids}
        seen_test_ids = {
            source_id
            for source_id in test_ids
            if short_prompt_by_id[source_id] in train_short_texts
        }
        unseen_test_ids = test_ids - seen_test_ids
        test_prompt_types = {short_prompt_by_id[source_id] for source_id in test_ids}
        unseen_prompt_types = test_prompt_types - train_short_texts
        prompt_status_by_seed[seed] = {
            "seen": seen_test_ids,
            "unseen": unseen_test_ids,
            "train_short_ids": train_short_ids,
        }
        prompt_rows.append(
            {
                "seed": seed,
                "source_groups": len(source_ids),
                "unique_short_prompt_texts": short_unique,
                "unique_long_prompt_texts": long_unique,
                "train_groups_with_short_prompt": len(train_short_ids),
                "unique_short_texts_seen_in_training": len(train_short_texts),
                "test_groups": len(test_ids),
                "test_groups_with_prompt_seen_in_training": len(seen_test_ids),
                "test_groups_with_unseen_prompt": len(unseen_test_ids),
                "distinct_unseen_test_prompt_texts": len(unseen_prompt_types),
                "seen_test_group_fraction": len(seen_test_ids) / len(test_ids),
                "interpretation": "image-only model; prompt-linked visual content overlap",
            }
        )

    predictions = read_csv(PREDICTIONS_PATH)
    grouped = defaultdict(dict)
    for row in predictions:
        if row["prompt_type"] != "short":
            continue
        key = (
            int(row["seed"]),
            row["train_pipeline"],
            row["test_pipeline"],
            int(row["source_id"]),
        )
        if row["label"] in grouped[key]:
            raise SystemExit(f"duplicate short-prompt prediction for {key}")
        grouped[key][row["label"]] = {
            "probability": float(row["fake_probability"]),
            "label_id": int(row["true_label"]),
        }

    metric_rows = []
    for seed in (2026, 2027, 2028):
        for train_pipeline in ("sdxl", "fooocus"):
            for test_pipeline in ("sdxl", "fooocus"):
                for status in ("seen", "unseen"):
                    selected_ids = prompt_status_by_seed[seed][status]
                    labels = []
                    scores = []
                    for source_id in sorted(selected_ids):
                        group = grouped[
                            (seed, train_pipeline, test_pipeline, source_id)
                        ]
                        if set(group) != {"real", "fake"}:
                            raise SystemExit(f"incomplete prediction group {source_id}")
                        for class_name in ("real", "fake"):
                            labels.append(group[class_name]["label_id"])
                            scores.append(group[class_name]["probability"])
                    if not selected_ids:
                        auroc = ""
                        balanced_accuracy = ""
                    else:
                        predicted = [int(score >= 0.5) for score in scores]
                        auroc = float(roc_auc_score(labels, scores))
                        balanced_accuracy = float(
                            balanced_accuracy_score(labels, predicted)
                        )
                    metric_rows.append(
                        {
                            "seed": seed,
                            "train_pipeline": train_pipeline,
                            "test_pipeline": test_pipeline,
                            "prompt_type": "short",
                            "prompt_status": status,
                            "source_groups": len(selected_ids),
                            "real_samples": len(selected_ids),
                            "generated_samples": len(selected_ids),
                            "auroc": auroc,
                            "balanced_accuracy_at_0_5": balanced_accuracy,
                            "inference_scope": "exploratory_small_prompt_clusters_no_ci",
                        }
                    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT_DIR / "prompt_overlap_by_seed.csv", prompt_rows)
    write_csv(OUTPUT_DIR / "prompt_overlap_metrics.csv", metric_rows)
    print(
        f"Unique prompts short/long: {short_unique}/{long_unique}. "
        "Wrote prompt-overlap counts and exploratory metrics."
    )


if __name__ == "__main__":
    main()