import csv
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import psutil
import sklearn
import torch
import torch.nn.functional as functional
import torchvision
import yaml
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from torchvision.transforms.functional import pil_to_tensor


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "data_manifest.csv"
SPLIT_DIR = ROOT / "data" / "splits"
CONFIG_PATH = ROOT / "configs" / "experiment_v1.yaml"
OUTPUT_ROOT = ROOT / "experiments" / "codec_sensitivity"
EXPECTED_WEIGHT_SHA256 = "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"
VARIANTS = {
    "png_roundtrip": {"format": "PNG", "quality": None},
    "jpeg_q95": {"format": "JPEG", "quality": 95},
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def image_key(source_id, label, pipeline, prompt_type):
    return (int(source_id), label, pipeline, prompt_type)


def make_features(variant, manifest, data_root, model, mean, std):
    feature_vectors = []
    sample_keys = []
    started = time.perf_counter()
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    read_seconds = 0.0
    preprocessing_seconds = 0.0
    inference_seconds = 0.0

    for index, row in enumerate(manifest, start=1):
        image_path = data_root / row["local_path"]
        read_started = time.perf_counter()
        image_bytes = image_path.read_bytes()
        actual_sha256 = hashlib.sha256(image_bytes).hexdigest()
        if actual_sha256 != row["sha256"]:
            raise SystemExit(f"image hash mismatch at {row['local_path']}")
        with Image.open(io.BytesIO(image_bytes)) as source:
            original = source.convert("RGB")
            actual_metadata = (original.width, original.height)
        expected_metadata = (int(row["width"]), int(row["height"]))
        if actual_metadata != expected_metadata:
            raise SystemExit(f"image dimensions mismatch at {row['local_path']}")
        read_seconds += time.perf_counter() - read_started

        preprocess_started = time.perf_counter()
        tensor = pil_to_tensor(original).float().div_(255.0).unsqueeze(0)
        tensor = functional.interpolate(
            tensor,
            size=(480, 640),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        rgb_array = (
            tensor[0]
            .mul(255.0)
            .round()
            .clamp(0, 255)
            .to(torch.uint8)
            .permute(1, 2, 0)
            .numpy()
        )
        normalized_640 = Image.fromarray(rgb_array, mode="RGB")
        buffer = io.BytesIO()
        variant_settings = VARIANTS[variant]
        if variant_settings["format"] == "PNG":
            normalized_640.save(buffer, format="PNG", optimize=False)
        else:
            normalized_640.save(
                buffer,
                format="JPEG",
                quality=variant_settings["quality"],
                subsampling=0,
                optimize=False,
                progressive=False,
            )
        buffer.seek(0)
        with Image.open(buffer) as encoded:
            round_trip = encoded.convert("RGB")
            round_trip.load()
        tensor = pil_to_tensor(round_trip).float().div_(255.0).unsqueeze(0)
        tensor = functional.interpolate(
            tensor,
            size=(168, 224),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        tensor = (tensor - mean) / std
        preprocessing_seconds += time.perf_counter() - preprocess_started

        inference_started = time.perf_counter()
        with torch.inference_mode():
            feature = model.avgpool(model.features(tensor)).flatten(1).numpy()[0]
        inference_seconds += time.perf_counter() - inference_started
        if feature.shape != (576,) or not np.isfinite(feature).all():
            raise SystemExit(f"invalid feature vector at row {index}")
        feature_vectors.append(feature.astype(np.float32, copy=False))
        sample_keys.append(
            (
                int(row["source_id"]),
                row["label"],
                row["pipeline"],
                row["prompt_type"],
            )
        )
        peak_rss = max(peak_rss, process.memory_info().rss)
        if index % 250 == 0 or index == len(manifest):
            print(f"{variant}: extracted {index}/{len(manifest)}", flush=True)

    features = np.stack(feature_vectors)
    keys = np.asarray(sample_keys, dtype=str)
    if features.shape != (3750, 576) or keys.shape != (3750, 4):
        raise SystemExit(f"unexpected feature/key shapes: {features.shape}, {keys.shape}")
    timing = {
        "variant": variant,
        "image_count": len(manifest),
        "feature_shape": list(features.shape),
        "feature_dtype": str(features.dtype),
        "elapsed_seconds": time.perf_counter() - started,
        "read_seconds_total": read_seconds,
        "preprocessing_seconds_total": preprocessing_seconds,
        "inference_seconds_total": inference_seconds,
        "peak_rss_bytes": peak_rss,
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "codec_roundtrip": VARIANTS[variant],
        "resize_order": "source RGB to 640x480, 8-bit round trip, then 224x168",
        "rounding": "round-to-nearest uint8 before codec round trip",
        "weights_sha256": EXPECTED_WEIGHT_SHA256,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "python_version": sys.version,
    }
    return features, keys, timing


def fit_model(train_x, train_y, c_value, seed):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(train_x)
    classifier = LogisticRegression(
        C=float(c_value),
        solver="lbfgs",
        max_iter=5000,
        random_state=seed,
    )
    classifier.fit(scaled, train_y)
    return scaler, classifier


def predict(scaler, classifier, features):
    return classifier.predict_proba(scaler.transform(features))[:, 1]


def write_condition_results(variant, features, keys, manifest, config, data_manifest_sha, variant_config_sha, run_dir):
    lookup = {
        image_key(*key): feature
        for key, feature in zip(keys, features)
    }
    manifest_by_key = {
        image_key(
            row["source_id"], row["label"], row["pipeline"], row["prompt_type"]
        ): row
        for row in manifest
    }
    if set(lookup) != set(manifest_by_key):
        raise SystemExit("feature keys do not match the manifest")
    c_values = tuple(config["classifier"]["c_candidates"])
    threshold = float(config["classifier"]["test_probability_threshold"])
    metrics = []
    predictions = []
    hyperparameters = []
    started = time.perf_counter()

    for seed in (2026, 2027, 2028):
        split_path = SPLIT_DIR / f"seed_{seed}.csv"
        split_rows = read_csv(split_path)
        split_sha = hashlib.sha256(split_path.read_bytes()).hexdigest()
        split_by_id = {int(row["source_id"]): row for row in split_rows}
        train_ids = sorted(
            source_id for source_id, row in split_by_id.items() if row["split"] == "train"
        )
        validation_ids = sorted(
            source_id
            for source_id, row in split_by_id.items()
            if row["split"] == "validation"
        )
        test_ids = sorted(
            source_id for source_id, row in split_by_id.items() if row["split"] == "test"
        )
        if (len(train_ids), len(validation_ids), len(test_ids)) != (525, 113, 112):
            raise SystemExit(f"unexpected split sizes for seed {seed}")

        for train_pipeline in ("sdxl", "fooocus"):
            train_features = []
            train_labels = []
            validation_features = []
            validation_labels = []
            for source_id in train_ids:
                prompt = split_by_id[source_id]["train_prompt_choice"]
                real_key = image_key(source_id, "real", "coco", "none")
                fake_key = image_key(source_id, "fake", train_pipeline, prompt)
                train_features.extend((lookup[real_key], lookup[fake_key]))
                train_labels.extend((0, 1))
            for source_id in validation_ids:
                prompt = split_by_id[source_id]["train_prompt_choice"]
                real_key = image_key(source_id, "real", "coco", "none")
                fake_key = image_key(source_id, "fake", train_pipeline, prompt)
                validation_features.extend((lookup[real_key], lookup[fake_key]))
                validation_labels.extend((0, 1))
            train_features = np.stack(train_features)
            train_labels = np.asarray(train_labels, dtype=np.int64)
            validation_features = np.stack(validation_features)
            validation_labels = np.asarray(validation_labels, dtype=np.int64)

            trials = []
            for c_value in c_values:
                trial_scaler, trial_classifier = fit_model(
                    train_features, train_labels, c_value, seed
                )
                validation_scores = predict(
                    trial_scaler, trial_classifier, validation_features
                )
                validation_ba = balanced_accuracy_score(
                    validation_labels,
                    (validation_scores >= threshold).astype(np.int64),
                )
                trials.append((validation_ba, c_value))
            best_validation_ba = max(value for value, _ in trials)
            selected_c = min(
                value for score, value in trials if score == best_validation_ba
            )
            scaler, classifier = fit_model(
                train_features, train_labels, selected_c, seed
            )
            model_dir = run_dir / "models"
            model_dir.mkdir(parents=True, exist_ok=True)
            model_path = model_dir / f"seed_{seed}_{train_pipeline}.joblib"
            joblib.dump({"scaler": scaler, "classifier": classifier}, model_path)
            hyperparameters.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "train_pipeline": train_pipeline,
                    "selected_C": selected_c,
                    "validation_balanced_accuracy": best_validation_ba,
                    "threshold": threshold,
                    "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                }
            )

            for test_pipeline in ("sdxl", "fooocus"):
                for prompt_type in ("short", "long"):
                    test_features = []
                    labels = []
                    sample_keys = []
                    for source_id in test_ids:
                        real_key = image_key(source_id, "real", "coco", "none")
                        fake_key = image_key(
                            source_id, "fake", test_pipeline, prompt_type
                        )
                        test_features.extend((lookup[real_key], lookup[fake_key]))
                        labels.extend((0, 1))
                        sample_keys.extend((real_key, fake_key))
                    scores = predict(scaler, classifier, np.stack(test_features))
                    labels_array = np.asarray(labels, dtype=np.int64)
                    predicted = (scores >= threshold).astype(np.int64)
                    metrics.append(
                        {
                            "variant": variant,
                            "seed": seed,
                            "train_pipeline": train_pipeline,
                            "test_pipeline": test_pipeline,
                            "prompt_type": prompt_type,
                            "n_real": len(test_ids),
                            "n_fake": len(test_ids),
                            "selected_C": selected_c,
                            "validation_balanced_accuracy": best_validation_ba,
                            "threshold": threshold,
                            "auroc": float(roc_auc_score(labels_array, scores)),
                            "balanced_accuracy": float(
                                balanced_accuracy_score(labels_array, predicted)
                            ),
                        }
                    )
                    for key, label, score, predicted_label in zip(
                        sample_keys, labels_array, scores, predicted
                    ):
                        manifest_row = manifest_by_key[key]
                        predictions.append(
                            {
                                "variant": variant,
                                "seed": seed,
                                "train_pipeline": train_pipeline,
                                "test_pipeline": test_pipeline,
                                "prompt_type": prompt_type,
                                "source_id": key[0],
                                "label": manifest_row["label"],
                                "true_label": int(label),
                                "predicted_label": int(predicted_label),
                                "fake_probability": float(score),
                                "threshold": threshold,
                                "input_sha256": manifest_row["sha256"],
                                "data_manifest_sha256": data_manifest_sha,
                                "variant_config_sha256": variant_config_sha,
                                "split_sha256": split_sha,
                            }
                        )

    write_csv(run_dir / "metrics_per_condition.csv", metrics)
    write_csv(run_dir / "predictions.csv", predictions)
    write_csv(run_dir / "selected_hyperparameters.csv", hyperparameters)
    summary = {
        "status": "complete",
        "variant": variant,
        "elapsed_model_fit_and_inference_seconds": time.perf_counter() - started,
        "trained_models": len(hyperparameters),
        "metric_conditions": len(metrics),
        "prediction_rows": len(predictions),
        "data_manifest_sha256": data_manifest_sha,
        "variant_config_sha256": variant_config_sha,
        "cross_seed_test_overlap": {
            "2026_2027": 15,
            "2026_2028": 19,
            "2027_2028": 17,
        },
        "interpretation": (
            "Sensitivity to an intermediate codec round trip; not a causal "
            "decomposition of generator, resolution, or prior compression history."
        ),
    }
    (run_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"{variant}: wrote {len(metrics)} metrics and {len(predictions)} predictions",
        flush=True,
    )


def main():
    data_root_value = os.environ.get("COCOXGEN_DATA_DIR")
    if data_root_value:
        data_root = Path(data_root_value).expanduser().resolve()
    else:
        local_app_data = Path(
            os.environ.get("LOCALAPPDATA", str(Path.home() / ".cache"))
        )
        data_root = (local_app_data / "cocoxgen-course-data").resolve()
    if not data_root.is_dir():
        raise SystemExit("COCOXGEN_DATA_DIR must point to the existing local image cache")

    torch_home_value = os.environ.get("COCOXGEN_TORCH_HOME")
    if torch_home_value:
        torch_home = Path(torch_home_value).expanduser().resolve()
    else:
        local_app_data = Path(
            os.environ.get("LOCALAPPDATA", str(Path.home() / ".cache"))
        )
        torch_home = local_app_data / "cocoxgen-course-cache" / "torch-cache"
    torch_home.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(torch_home))
    torch.set_num_threads(2)
    torch.manual_seed(2026)

    manifest = read_csv(MANIFEST_PATH)
    if len(manifest) != 3750 or len({int(row["source_id"]) for row in manifest}) != 750:
        raise SystemExit("registered manifest count check failed")
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = mobilenet_v3_small(weights=weights).cpu().eval()
    checkpoint = torch_home / "checkpoints" / "mobilenet_v3_small-047dcff4.pth"
    actual_weight_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if actual_weight_sha != EXPECTED_WEIGHT_SHA256:
        raise SystemExit("MobileNetV3-Small checkpoint SHA-256 mismatch")
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    manifest_sha = hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()

    protocol = {
        "purpose": "sensitivity to a common codec round trip at 640x480",
        "variants": VARIANTS,
        "common_preprocessing": [
            "decode original image to RGB",
            "bilinear antialias resize to 640x480",
            "round to 8-bit RGB",
            "encode and decode using the variant codec",
            "bilinear antialias resize to 224x168",
            "ImageNet channel normalization",
        ],
        "model_and_training": (
            "same MobileNetV3-Small ImageNet1K_V1 frozen features, "
            "source-ID splits, validation selection, logistic regression, "
            "and 0.5 threshold as the registered primary protocol"
        ),
        "limits": (
            "the common round trip does not remove prior JPEG compression or "
            "the extra 1152x864-to-640x480 resampling for SDXL"
        ),
    }
    protocol_path = OUTPUT_ROOT / "codec_sensitivity_protocol.json"
    protocol_path.parent.mkdir(parents=True, exist_ok=True)
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    protocol_sha = hashlib.sha256(protocol_path.read_bytes()).hexdigest()

    for variant in VARIANTS:
        features, keys, timing = make_features(
            variant, manifest, data_root, model, mean, std
        )
        run_dir = OUTPUT_ROOT / variant
        feature_dir = run_dir / "features"
        feature_dir.mkdir(parents=True, exist_ok=True)
        feature_path = feature_dir / f"mobilenet_v3_small_{variant}.npz"
        np.savez_compressed(feature_path, features=features, keys=keys)
        timing.update(
            {
                "feature_archive": feature_path.relative_to(ROOT).as_posix(),
                "feature_archive_sha256": hashlib.sha256(
                    feature_path.read_bytes()
                ).hexdigest(),
                "feature_extraction_script_sha256": hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest(),
                "protocol_sha256": protocol_sha,
            }
        )
        (feature_dir / "feature_timing.json").write_text(
            json.dumps(timing, indent=2), encoding="utf-8"
        )
        write_condition_results(
            variant,
            features,
            keys,
            manifest,
            config,
            manifest_sha,
            protocol_sha,
            run_dir,
        )
        del features, keys


if __name__ == "__main__":
    main()