import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


DATA_DIR = Path(os.environ.get("COCOXGEN_DATA_DIR", Path(os.environ["LOCALAPPDATA"]) / "cocoxgen-course-data")).resolve()
MANIFEST_PATH = Path("data/data_manifest.csv")
LICENSE_PATH = Path("data/license_audit/cocoxgen_license_metadata.csv")
CANDIDATE_PATH = Path("data/data_manifest_candidates.csv")
SPLIT_DIR = Path("data/splits")
OUTPUT_PATH = Path("reports/data_download/dataset-audit.json")
EXCLUDED_LICENSES = {3, 6}
EXPECTED_SPLITS = {"train": 525, "validation": 113, "test": 112}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise SystemExit(message)


manifest = read_csv(MANIFEST_PATH)
candidates = read_csv(CANDIDATE_PATH)
license_rows = read_csv(LICENSE_PATH)
require(len(manifest) == 3750, f"unexpected manifest rows: {len(manifest)}")
require(len(candidates) == 3750, "candidate manifest row count mismatch")
source_ids = {int(row["source_id"]) for row in manifest}
require(len(source_ids) == 750, f"unexpected source groups: {len(source_ids)}")
require(source_ids == {int(row["source_id"]) for row in candidates}, "downloaded source IDs differ from candidates")
require(not any(int(row["license_id"]) in EXCLUDED_LICENSES for row in manifest), "NoDerivs license found in manifest")
require(all(len(row["sha256"]) == 64 for row in manifest), "missing SHA-256 values")
require(len({row["local_path"] for row in manifest}) == 3750, "duplicate manifest paths")

license_by_id = {int(row["source_id"]): row for row in license_rows}
groups = defaultdict(list)
label_counts = Counter()
pipeline_counts = Counter()
total_bytes = 0

for row in manifest:
    source_id = int(row["source_id"])
    license_row = license_by_id[source_id]
    require(int(row["license_id"]) == int(license_row["license_id"]), f"license mismatch: {source_id}")
    require(row["license_url"] == license_row["license_url"], f"license URL mismatch: {source_id}")
    relative = Path(row["local_path"])
    require(not relative.is_absolute() and ".." not in relative.parts, "unsafe manifest path")
    image_path = (DATA_DIR / relative).resolve()
    require(image_path.is_relative_to(DATA_DIR), "image path escapes cache")
    require(image_path.is_file(), f"missing image: {image_path}")
    file_size = image_path.stat().st_size
    require(file_size == int(row["bytes"]), f"byte count mismatch: {image_path}")
    require(hashlib.sha256(image_path.read_bytes()).hexdigest() == row["sha256"], f"SHA-256 mismatch: {image_path}")
    with Image.open(image_path) as image:
        image.verify()
    with Image.open(image_path) as image:
        require((image.width, image.height, image.format) == (int(row["width"]), int(row["height"]), row["format"]), f"image metadata mismatch: {image_path}")
    groups[source_id].append(row)
    label_counts[row["label"]] += 1
    pipeline_counts[row["pipeline"]] += 1
    total_bytes += file_size

for source_id, rows in groups.items():
    real = [row for row in rows if row["label"] == "real"]
    fake = [row for row in rows if row["label"] == "fake"]
    require(len(real) == 1 and len(fake) == 4, f"incomplete source group: {source_id}")
    for pipeline in ("sdxl", "fooocus"):
        prompts = [row["prompt_type"] for row in fake if row["pipeline"] == pipeline]
        require(Counter(prompts) == {"short": 1, "long": 1}, f"prompt mismatch: {source_id}/{pipeline}")

split_summaries = []
for seed in (2026, 2027, 2028):
    candidate_rows = read_csv(SPLIT_DIR / f"candidate_seed_{seed}.csv")
    if len(candidate_rows) != 750 or {int(row["source_id"]) for row in candidate_rows} != source_ids:
        raise SystemExit(f"seed {seed} candidate split mismatch")
    rows = read_csv(SPLIT_DIR / f"seed_{seed}.csv")
    require(len(rows) == 750, f"seed {seed} rows mismatch")
    require({int(row["source_id"]) for row in rows} == source_ids, f"seed {seed} coverage mismatch")
    require(all(row["status"] == "registered_experiment_v1" for row in rows), f"seed {seed} not registered")
    manifest_sha = hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()
    require({row["data_manifest_sha256"] for row in rows} == {manifest_sha}, f"seed {seed} manifest hash mismatch")
    split_ids = {name: {int(row["source_id"]) for row in rows if row["split"] == name} for name in EXPECTED_SPLITS}
    require({name: len(ids) for name, ids in split_ids.items()} == EXPECTED_SPLITS, f"seed {seed} split counts mismatch")
    require(not (split_ids["train"] & split_ids["validation"] or split_ids["train"] & split_ids["test"] or split_ids["validation"] & split_ids["test"]), f"seed {seed} leakage")
    prompts = {}
    for name in ("train", "validation"):
        counts = Counter(row["train_prompt_choice"] for row in rows if row["split"] == name)
        require(set(counts) == {"short", "long"} and abs(counts["short"] - counts["long"]) == 1, f"seed {seed} prompt imbalance")
        prompts[name] = dict(counts)
    require(all(row["train_prompt_choice"] == "both" for row in rows if row["split"] == "test"), f"seed {seed} test prompt strata missing")
    split_summaries.append({"seed": seed, "groups": EXPECTED_SPLITS, "balanced_prompt_choices": prompts, "source_ids_disjoint": True, "split_status": "registered_experiment_v1"})

seed_test_groups = {}
for seed in (2026, 2027, 2028):
    rows = read_csv(SPLIT_DIR / f"seed_{seed}.csv")
    seed_test_groups[seed] = {int(row["source_id"]) for row in rows if row["split"] == "test"}
test_overlap = {
    f"{first}_{second}": len(seed_test_groups[first] & seed_test_groups[second])
    for first, second in ((2026, 2027), (2026, 2028), (2027, 2028))
}
image_files = [path for path in (DATA_DIR / "images").rglob("*") if path.is_file() and not path.name.endswith((".tmp", ".part"))]
require(len(image_files) == 3750, f"unexpected cached image count: {len(image_files)}")
summary = {
    "status": "dataset_integrity_pass",
    "source_id_count": len(source_ids),
    "image_count": len(manifest),
    "label_counts": dict(label_counts),
    "pipeline_counts": dict(pipeline_counts),
    "total_image_bytes": total_bytes,
    "data_dir": str(DATA_DIR),
    "images_inside_project": False,
    "sha256_verified": True,
    "dimensions_and_formats_verified": True,
    "source_groups_complete": True,
    "license_metadata_matched": True,
    "NoDerivs_excluded": True,
    "split_candidates": split_summaries,
    "cross_seed_test_id_overlap": test_overlap,
}
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
