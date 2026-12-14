import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn.functional as functional
import torchvision
from PIL import Image
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from torchvision.transforms.functional import pil_to_tensor


DATA_DIR = Path(
    os.environ.get(
        "COCOXGEN_DATA_DIR",
        str(Path(os.environ["LOCALAPPDATA"]) / "cocoxgen-course-data"),
    )
).resolve()
MANIFEST_PATH = Path("data/data_manifest.csv")
FEATURE_DIR = DATA_DIR / "features"
FEATURE_PATH = FEATURE_DIR / "mobilenet_v3_small_imagenet1k_640x480_then_224x168.npz"
TIMING_PATH = FEATURE_DIR / "feature_timing.json"
TORCH_CACHE_DIR = Path(
    os.environ.get(
        "COCOXGEN_TORCH_HOME",
        str(
            Path(
                os.environ.get(
                    "LOCALAPPDATA",
                    str(Path.home() / ".cache"),
                )
            )
            / "cocoxgen-course-cache"
            / "torch-cache"
        ),
    )
).expanduser().resolve()
WEIGHT_PATH = (
    TORCH_CACHE_DIR
    / "checkpoints"
    / "mobilenet_v3_small-047dcff4.pth"
)
EXPECTED_WEIGHT_SHA256 = "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"
MAX_SECONDS = 15 * 60
MAX_RSS_BYTES = 4 * 1024**3


def read_manifest():
    with MANIFEST_PATH.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 3750 or len({int(row["source_id"]) for row in rows}) != 750:
        raise SystemExit("final data manifest count check failed")
    return rows


def main():
    if not WEIGHT_PATH.is_file():
        raise SystemExit(f"cached model weights not found: {WEIGHT_PATH}")
    actual_weight_sha256 = hashlib.sha256(WEIGHT_PATH.read_bytes()).hexdigest()
    if actual_weight_sha256 != EXPECTED_WEIGHT_SHA256:
        raise SystemExit("cached MobileNet weight SHA-256 mismatch")

    rows = read_manifest()
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    torch.hub.set_dir(str(TORCH_CACHE_DIR))
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model_started = time.perf_counter()
    model = mobilenet_v3_small(weights=weights).cpu().eval()
    model_load_seconds = time.perf_counter() - model_started

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    feature_vectors = []
    sample_keys = []
    read_seconds_total = 0.0
    preprocess_seconds_total = 0.0
    inference_seconds_total = 0.0
    started = time.perf_counter()
    process = psutil.Process()
    peak_rss_bytes = process.memory_info().rss

    for index, row in enumerate(rows, start=1):
        if time.perf_counter() - started > MAX_SECONDS:
            raise SystemExit("15-minute full feature extraction budget exceeded")
        image_path = DATA_DIR / row["local_path"]
        read_started = time.perf_counter()
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            tensor = pil_to_tensor(image).float().div_(255.0).unsqueeze(0)
        read_seconds_total += time.perf_counter() - read_started

        preprocess_started = time.perf_counter()
        tensor = functional.interpolate(
            tensor,
            size=(480, 640),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        tensor = functional.interpolate(
            tensor,
            size=(168, 224),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        tensor = (tensor - mean) / std
        preprocess_seconds_total += time.perf_counter() - preprocess_started

        inference_started = time.perf_counter()
        with torch.inference_mode():
            features = model.avgpool(model.features(tensor)).flatten(1).numpy()[0]
        inference_seconds_total += time.perf_counter() - inference_started
        if features.shape != (576,) or not np.isfinite(features).all():
            raise SystemExit(f"invalid feature vector at row {index}")
        feature_vectors.append(features.astype(np.float32, copy=False))
        sample_keys.append(
            (
                int(row["source_id"]),
                row["label"],
                row["pipeline"],
                row["prompt_type"],
            )
        )
        peak_rss_bytes = max(peak_rss_bytes, process.memory_info().rss)
        if index % 250 == 0 or index == len(rows):
            print(f"extracted {index}/{len(rows)} feature vectors", flush=True)

    elapsed = time.perf_counter() - started
    feature_array = np.stack(feature_vectors)
    key_array = np.array(sample_keys, dtype=str)
    if feature_array.shape != (3750, 576):
        raise SystemExit(f"unexpected feature matrix shape: {feature_array.shape}")
    if elapsed > MAX_SECONDS or peak_rss_bytes > MAX_RSS_BYTES:
        raise SystemExit("full feature extraction exceeded time or RSS budget")

    np.savez_compressed(FEATURE_PATH, features=feature_array, keys=key_array)
    summary = {
        "status": "complete",
        "image_count": len(rows),
        "feature_shape": list(feature_array.shape),
        "feature_dtype": str(feature_array.dtype),
        "model_load_seconds": model_load_seconds,
        "feature_extraction_seconds": elapsed,
        "read_seconds_total": read_seconds_total,
        "preprocess_seconds_total": preprocess_seconds_total,
        "inference_seconds_total": inference_seconds_total,
        "peak_rss_bytes": peak_rss_bytes,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "python_version": sys.version,
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "weights": str(weights),
        "weights_sha256": actual_weight_sha256,
        "feature_extraction_script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "features_path": str(FEATURE_PATH),
        "cuda_available": torch.cuda.is_available(),
    }
    TIMING_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
