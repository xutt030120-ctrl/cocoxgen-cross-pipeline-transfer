import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
import torch
import torchvision
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


DATA_DIR = Path(
    os.environ.get(
        "COCOXGEN_DATA_DIR",
        str(Path(os.environ["LOCALAPPDATA"]) / "cocoxgen-course-data"),
    )
).resolve()
FEATURES_PATH = DATA_DIR / "features" / "mobilenet_v3_small_imagenet1k_640x480_then_224x168.npz"
MANIFEST_PATH = Path("data/data_manifest.csv")
SPLIT_DIR = Path("data/splits")
CONFIG_PATH = Path("configs/experiment_v1.yaml")
RUN_DIR = Path("experiments/v1_protocol")
MODEL_DIR = RUN_DIR / "models"
PREDICTIONS_PATH = RUN_DIR / "predictions.csv"
METRICS_PATH = RUN_DIR / "metrics_per_condition.csv"
HYPERPARAMETERS_PATH = RUN_DIR / "selected_hyperparameters.csv"
SUMMARY_PATH = RUN_DIR / "run_summary.json"
SEEDS = (2026, 2027, 2028)
TRAIN_PIPELINES = ("sdxl", "fooocus")
TEST_PIPELINES = ("sdxl", "fooocus")
PROMPTS = ("short", "long")
C_VALUES = (0.01, 0.1, 1.0, 10.0)
THRESHOLD = 0.5
MAX_ITER = 5000


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def image_key(source_id, label, pipeline, prompt_type):
    return (int(source_id), label, pipeline, prompt_type)


def fit_scaler_and_classifier(train_x, train_y, c_value, seed):
    scaler = StandardScaler()
    scaled_train = scaler.fit_transform(train_x)
    classifier = LogisticRegression(
        C=c_value,
        solver="lbfgs",
        max_iter=MAX_ITER,
        random_state=seed,
    )
    classifier.fit(scaled_train, train_y)
    return scaler, classifier


def predict(scaler, classifier, values):
    scaled = scaler.transform(values)
    return classifier.predict_proba(scaled)[:, 1]


def balanced_accuracy(scores, labels):
    predictions = (scores >= THRESHOLD).astype(np.int64)
    return balanced_accuracy_score(labels, predictions)


def main():
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    manifest = read_csv(MANIFEST_PATH)
    if len(manifest) != 3750:
        raise SystemExit("final data manifest must contain 3750 verified images")

    manifest_by_key = {}
    for row in manifest:
        key = image_key(row["source_id"], row["label"], row["pipeline"], row["prompt_type"])
        if key in manifest_by_key:
            raise SystemExit(f"duplicate manifest key: {key}")
        manifest_by_key[key] = row

    if not FEATURES_PATH.is_file():
        raise SystemExit(f"feature archive not found: {FEATURES_PATH}")
    archive = np.load(FEATURES_PATH, allow_pickle=False)
    feature_array = archive["features"]
    key_array = archive["keys"]
    if feature_array.shape != (3750, 576) or key_array.shape != (3750, 4):
        raise SystemExit(f"unexpected feature archive shapes: {feature_array.shape}, {key_array.shape}")
    if not np.isfinite(feature_array).all():
        raise SystemExit("feature archive contains non-finite values")
    features_lookup = {}
    for key_values, vector in zip(key_array, feature_array):
        source_id, label, pipeline, prompt_type = (str(value) for value in key_values)
        key = image_key(source_id, label, pipeline, prompt_type)
        if key not in manifest_by_key:
            raise SystemExit(f"feature key absent from manifest: {key}")
        features_lookup[key] = vector
    if set(features_lookup) != set(manifest_by_key):
        raise SystemExit("feature and manifest key sets differ")

    manifest_sha256 = hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    if config["dataset"]["source_groups"] != 750 or config["dataset"]["images"] != 3750:
        raise SystemExit("registered YAML dataset dimensions disagree with the manifest")
    if config["splits"]["seeds"] != list(SEEDS):
        raise SystemExit("registered YAML seeds disagree with the runner")
    if config["splits"]["train_validation_test_groups"] != [525, 113, 112]:
        raise SystemExit("registered YAML split sizes disagree with the runner")
    if config["preprocessing"]["stages"] != ["original_to_640x480", "640x480_to_224x168"]:
        raise SystemExit("registered YAML preprocessing stages disagree with feature extraction")
    if config["classifier"]["c_candidates"] != list(C_VALUES):
        raise SystemExit("registered YAML C candidates disagree with the runner")
    if config["classifier"]["pipeline"] != "StandardScaler_then_LogisticRegression":
        raise SystemExit("registered YAML classifier pipeline differs from the runner")
    if config["classifier"]["solver"] != "lbfgs" or config["classifier"]["max_iter"] != MAX_ITER:
        raise SystemExit("registered YAML logistic regression settings differ from the runner")
    if config["classifier"]["class_balance"] != "one_real_to_one_generated_per_training_source_group":
        raise SystemExit("registered YAML class balance differs from the runner")
    if float(config["classifier"]["test_probability_threshold"]) != THRESHOLD:
        raise SystemExit("registered YAML test threshold disagrees with the runner")
    expected_matrix = [
        "SDXL_to_SDXL",
        "SDXL_to_Fooocus",
        "Fooocus_to_Fooocus",
        "Fooocus_to_SDXL",
    ]
    if config["evaluation"]["train_test_matrix"] != expected_matrix:
        raise SystemExit("registered YAML train/test matrix disagrees with the runner")
    if config["evaluation"]["primary_metrics"] != ["AUROC", "balanced_accuracy"]:
        raise SystemExit("registered YAML metrics disagree with the runner")
    if config["evaluation"]["paired_bootstrap_unit"] != "COCO_source_id":
        raise SystemExit("registered YAML paired bootstrap unit is unsupported")
    if config["compute"]["device"] != "CPU" or config["compute"]["torch_threads"] != 2:
        raise SystemExit("registered YAML compute settings disagree with the runner")
    if config["interpretation"]["source_resolution_and_encoding_are_coupled_to_pipeline"] is not True:
        raise SystemExit("YAML must record pipeline-coupled resolution/encoding limits")
    if config["integrity"]["data_manifest_sha256"] != manifest_sha256:
        raise SystemExit("registered YAML manifest SHA-256 is stale")
    dataset_audit_path = Path(config["integrity"]["dataset_audit"])
    dataset_audit = json.loads(dataset_audit_path.read_text(encoding="utf-8"))
    if dataset_audit.get("status") != "dataset_integrity_pass":
        raise SystemExit("registered dataset integrity audit is not green")
    if dataset_audit.get("image_count") != len(manifest):
        raise SystemExit("registered dataset audit count differs from the final manifest")
    feature_timing = json.loads(
        (DATA_DIR / "features" / "feature_timing.json").read_text(encoding="utf-8")
    )
    if feature_timing["weights_sha256"] != config["model"]["weights_sha256"]:
        raise SystemExit("feature weights differ from the registered YAML")
    if feature_timing["feature_shape"] != [3750, 576]:
        raise SystemExit("feature timing file does not match the feature archive")
    feature_archive_sha256 = hashlib.sha256(FEATURES_PATH.read_bytes()).hexdigest()
    config_sha256 = hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()
    predictions = []
    metric_rows = []
    hyperparameter_rows = []
    run_started = time.time()

    for seed in SEEDS:
        split_path = SPLIT_DIR / f"seed_{seed}.csv"
        split_rows = read_csv(split_path)
        if len(split_rows) != 750 or any(row["status"] != "registered_experiment_v1" for row in split_rows):
            raise SystemExit(f"seed {seed} split is not formally registered")
        if {row["data_manifest_sha256"] for row in split_rows} != {manifest_sha256}:
            raise SystemExit(f"seed {seed} is bound to a stale manifest")
        split_sha256 = hashlib.sha256(split_path.read_bytes()).hexdigest()
        split_by_id = {int(row["source_id"]): row for row in split_rows}
        if len(split_by_id) != 750:
            raise SystemExit(f"duplicate source ID in seed {seed} split")

        train_ids = sorted(source_id for source_id, row in split_by_id.items() if row["split"] == "train")
        validation_ids = sorted(source_id for source_id, row in split_by_id.items() if row["split"] == "validation")
        test_ids = sorted(source_id for source_id, row in split_by_id.items() if row["split"] == "test")
        if (len(train_ids), len(validation_ids), len(test_ids)) != (525, 113, 112):
            raise SystemExit(f"unexpected split sizes for seed {seed}")

        for train_pipeline in TRAIN_PIPELINES:
            train_x = []
            train_y = []
            train_keys = []
            for source_id in train_ids:
                choice = split_by_id[source_id]["train_prompt_choice"]
                real_key = image_key(source_id, "real", "coco", "none")
                fake_key = image_key(source_id, "fake", train_pipeline, choice)
                if real_key not in features_lookup or fake_key not in features_lookup:
                    raise SystemExit(f"training sample missing at source ID {source_id}")
                train_x.extend([features_lookup[real_key], features_lookup[fake_key]])
                train_y.extend([0, 1])
                train_keys.extend([real_key, fake_key])
            train_x = np.stack(train_x)
            train_y = np.asarray(train_y, dtype=np.int64)
            if np.bincount(train_y).tolist() != [525, 525]:
                raise SystemExit("training labels are not balanced")

            validation_x = []
            validation_y = []
            for source_id in validation_ids:
                choice = split_by_id[source_id]["train_prompt_choice"]
                real_key = image_key(source_id, "real", "coco", "none")
                fake_key = image_key(source_id, "fake", train_pipeline, choice)
                validation_x.extend([features_lookup[real_key], features_lookup[fake_key]])
                validation_y.extend([0, 1])
            validation_x = np.stack(validation_x)
            validation_y = np.asarray(validation_y, dtype=np.int64)

            validation_trials = []
            for c_value in C_VALUES:
                trial_scaler, trial_classifier = fit_scaler_and_classifier(
                    train_x, train_y, c_value, seed
                )
                validation_scores = predict(trial_scaler, trial_classifier, validation_x)
                validation_ba = balanced_accuracy(validation_scores, validation_y)
                validation_trials.append((validation_ba, c_value))
            best_validation_ba = max(score for score, _ in validation_trials)
            selected_c = min(
                c_value for score, c_value in validation_trials if score == best_validation_ba
            )
            scaler, classifier = fit_scaler_and_classifier(
                train_x, train_y, selected_c, seed
            )
            model_path = MODEL_DIR / f"seed_{seed}_{train_pipeline}.joblib"
            joblib.dump({"scaler": scaler, "classifier": classifier}, model_path)
            model_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
            hyperparameter_rows.append(
                {
                    "seed": seed,
                    "train_pipeline": train_pipeline,
                    "selected_C": selected_c,
                    "validation_balanced_accuracy": best_validation_ba,
                    "c_candidates": ";".join(str(value) for value in C_VALUES),
                    "threshold": THRESHOLD,
                    "model_path": str(model_path),
                    "model_sha256": model_sha256,
                }
            )

            for test_pipeline in TEST_PIPELINES:
                for prompt_type in PROMPTS:
                    test_x = []
                    test_y = []
                    test_keys = []
                    for source_id in test_ids:
                        real_key = image_key(source_id, "real", "coco", "none")
                        fake_key = image_key(source_id, "fake", test_pipeline, prompt_type)
                        test_x.extend([features_lookup[real_key], features_lookup[fake_key]])
                        test_y.extend([0, 1])
                        test_keys.extend([real_key, fake_key])
                    test_x = np.stack(test_x)
                    test_y = np.asarray(test_y, dtype=np.int64)
                    scores = predict(scaler, classifier, test_x)
                    predictions_binary = (scores >= THRESHOLD).astype(np.int64)
                    auc = roc_auc_score(test_y, scores)
                    ba = balanced_accuracy_score(test_y, predictions_binary)
                    metric_rows.append(
                        {
                            "seed": seed,
                            "train_pipeline": train_pipeline,
                            "test_pipeline": test_pipeline,
                            "prompt_type": prompt_type,
                            "n_real": len(test_ids),
                            "n_fake": len(test_ids),
                            "selected_C": selected_c,
                            "validation_balanced_accuracy": best_validation_ba,
                            "threshold": THRESHOLD,
                            "auroc": auc,
                            "balanced_accuracy": ba,
                        }
                    )
                    for key, true_label, score, predicted_label in zip(
                        test_keys, test_y, scores, predictions_binary
                    ):
                        manifest_row = manifest_by_key[key]
                        predictions.append(
                            {
                                "seed": seed,
                                "train_pipeline": train_pipeline,
                                "test_pipeline": test_pipeline,
                                "prompt_type": prompt_type,
                                "source_id": key[0],
                                "label": manifest_row["label"],
                                "true_label": int(true_label),
                                "predicted_label": int(predicted_label),
                                "fake_probability": float(score),
                                "threshold": THRESHOLD,
                                "input_sha256": manifest_row["sha256"],
                                "data_manifest_sha256": manifest_sha256,
                                "config_sha256": config_sha256,
                                "split_sha256": split_sha256,
                            }
                        )

            print(
                f"completed seed={seed} train_pipeline={train_pipeline} selected_C={selected_c} ",
                flush=True,
            )

    write_csv(
        PREDICTIONS_PATH,
        predictions,
        list(predictions[0].keys()),
    )
    write_csv(METRICS_PATH, metric_rows, list(metric_rows[0].keys()))
    write_csv(
        HYPERPARAMETERS_PATH,
        hyperparameter_rows,
        list(hyperparameter_rows[0].keys()),
    )
    summary = {
        "status": "complete",
        "experiment_id": "v1_protocol",
        "started_unix_time": run_started,
        "elapsed_seconds": time.time() - run_started,
        "seed_count": len(SEEDS),
        "trained_models": len(hyperparameter_rows),
        "test_conditions": len(metric_rows),
        "prediction_rows": len(predictions),
        "feature_archive": str(FEATURES_PATH),
        "feature_archive_sha256": feature_archive_sha256,
        "feature_weights_sha256": feature_timing["weights_sha256"],
        "feature_shape": list(feature_array.shape),
        "registered_preprocessing_stages": config["preprocessing"]["stages"],
        "pipeline_source_encoding": {
            "COCO": "640x480 JPEG",
            "Fooocus": "640x480 PNG",
            "SDXL": "1152x864 JPEG",
            "interpretation": "pipeline is confounded with source resolution and encoding",
        },
        "data_manifest_sha256": manifest_sha256,
        "config_sha256": config_sha256,
        "run_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "feature_extraction_script_sha256": feature_timing[
            "feature_extraction_script_sha256"
        ],
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "scikit_learn_version": sklearn.__version__,
        "python_version": sys.version,
        "device": "cpu",
        "metrics_file": str(METRICS_PATH),
        "predictions_file": str(PREDICTIONS_PATH),
        "hyperparameters_file": str(HYPERPARAMETERS_PATH),
        "no_paper_claims_generated": True,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
