import csv
import json
import math
import urllib.request
from pathlib import Path

import numpy as np


COMMIT = "be9511965170e6e1bccbcdf1c1a49c99f1a6098b"
PROMPTS_URL = (
    "https://raw.githubusercontent.com/heikeadel/cocoxgen/"
    f"{COMMIT}/prompts.json"
)
LICENSE_CSV = Path("data/license_audit/cocoxgen_license_metadata.csv")
PROMPTS_PATH = Path("data/cocoxgen_metadata/prompts.json")
MANIFEST_PATH = Path("data/data_manifest_candidates.csv")
SPLIT_DIR = Path("data/splits")
EXCLUDED_LICENSE_IDS = {3, 6}
SEEDS = (2026, 2027, 2028)


def read_license_rows():
    with LICENSE_CSV.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1061:
        raise SystemExit(f"expected 1061 license rows, found {len(rows)}")
    ids = [int(row["source_id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate COCO source IDs in license metadata")
    return rows


def load_prompts():
    PROMPTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not PROMPTS_PATH.exists():
        request = urllib.request.Request(
            PROMPTS_URL,
            headers={"User-Agent": "COCOXGEN-course-manifest/1.0"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            content = response.read(5 * 1024 * 1024 + 1)
        if len(content) > 5 * 1024 * 1024:
            raise SystemExit("prompts.json exceeds the 5 MiB metadata limit")
        PROMPTS_PATH.write_bytes(content)
    payload = json.loads(PROMPTS_PATH.read_text(encoding="utf-8"))
    return {int(source_id): value for source_id, value in payload.items()}


def build_manifest(license_rows, prompts):
    id_to_license = {int(row["source_id"]): row for row in license_rows}
    eligible_ids = sorted(
        source_id
        for source_id, row in id_to_license.items()
        if int(row["license_id"]) not in EXCLUDED_LICENSE_IDS
    )
    if len(eligible_ids) != 750:
        raise SystemExit(f"expected 750 non-ND candidate IDs, found {len(eligible_ids)}")
    if set(eligible_ids) - set(prompts):
        raise SystemExit("license-eligible IDs are missing from prompts.json")

    rows = []
    repo = f"https://raw.githubusercontent.com/heikeadel/cocoxgen/{COMMIT}"
    for source_id in eligible_ids:
        license_row = id_to_license[source_id]
        for generator, extension, width, height, image_format in (
            ("sdxl", "jpg", 1152, 864, "JPEG"),
            ("fooocus", "png", 640, 480, "PNG"),
        ):
            for prompt_type in ("short", "long"):
                filename = f"{source_id}-{prompt_type}-{generator}.{extension}"
                rows.append(
                    {
                        "source_id": source_id,
                        "label": "fake",
                        "pipeline": generator,
                        "prompt_type": prompt_type,
                        "prompt_text": prompts[source_id]["extracted_prompts"][prompt_type],
                        "url": f"{repo}/{generator}/{filename}",
                        "width": width,
                        "height": height,
                        "format": image_format,
                        "license_id": license_row["license_id"],
                        "license_name": license_row["license_name"],
                        "license_url": license_row["license_url"],
                        "flickr_url": license_row["flickr_url"],
                        "operational_status": "candidate_non_ND_metadata_only",
                        "sha256": "",
                        "local_path": "",
                    }
                )
        rows.append(
            {
                "source_id": source_id,
                "label": "real",
                "pipeline": "coco",
                "prompt_type": "none",
                "prompt_text": "",
                "url": (
                    "https://s3.amazonaws.com/images.cocodataset.org/val2017/"
                    f"{source_id:012d}.jpg"
                ),
                "width": 640,
                "height": 480,
                "format": "JPEG",
                "license_id": license_row["license_id"],
                "license_name": license_row["license_name"],
                "license_url": license_row["license_url"],
                "flickr_url": license_row["flickr_url"],
                "operational_status": "candidate_non_ND_metadata_only",
                "sha256": "",
                "local_path": "",
            }
        )

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return eligible_ids, rows


def split_counts(sample_count):
    proportions = (0.70, 0.15, 0.15)
    raw = [sample_count * value for value in proportions]
    counts = [math.floor(value) for value in raw]
    remaining = sample_count - sum(counts)
    order = sorted(
        range(len(proportions)),
        key=lambda index: (-(raw[index] - counts[index]), index),
    )
    for index in order[:remaining]:
        counts[index] += 1
    return counts


def write_splits(eligible_ids):
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    counts = split_counts(len(eligible_ids))
    names = ("train", "validation", "test")
    summary = []

    for seed in SEEDS:
        generator = np.random.Generator(np.random.PCG64(seed))
        shuffled = np.array(eligible_ids, dtype=np.int64)
        generator.shuffle(shuffled)
        assignments = []
        offset = 0
        for split_name, count in zip(names, counts):
            for source_id in shuffled[offset : offset + count]:
                assignments.append((int(source_id), split_name))
            offset += count
        if offset != len(eligible_ids):
            raise SystemExit("split assignment did not consume all eligible IDs")

        split_rows = []
        split_summary = {name: {"groups": 0, "short_train_prompt": 0, "long_train_prompt": 0} for name in names}
        selected_by_id = {}
        for split_name in ("train", "validation"):
            split_ids = sorted(source_id for source_id, name in assignments if name == split_name)
            prompt_choices = ["short"] * (len(split_ids) // 2)
            prompt_choices += ["long"] * (len(split_ids) - len(prompt_choices))
            generator.shuffle(prompt_choices)
            selected_by_id.update(zip(split_ids, prompt_choices))
        for source_id, split_name in sorted(assignments):
            selected_prompt = "both" if split_name == "test" else selected_by_id[source_id]
            split_rows.append(
                {
                    "source_id": source_id,
                    "split": split_name,
                    "train_prompt_choice": selected_prompt,
                    "seed": seed,
                    "rng": "numpy.PCG64",
                    "status": "candidate_pending_final_license_confirmation_and_data_audit",
                }
            )
            split_summary[split_name]["groups"] += 1
            if selected_prompt in ("short", "long"):
                split_summary[split_name][f"{selected_prompt}_train_prompt"] += 1

        assigned = {name: {row["source_id"] for row in split_rows if row["split"] == name} for name in names}
        if any(assigned[left] & assigned[right] for left, right in (("train", "validation"), ("train", "test"), ("validation", "test"))):
            raise SystemExit(f"source ID leakage in seed {seed}")
        if set.union(*assigned.values()) != set(eligible_ids):
            raise SystemExit(f"source ID coverage mismatch in seed {seed}")

        output_path = SPLIT_DIR / f"candidate_seed_{seed}.csv"
        with output_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=split_rows[0].keys())
            writer.writeheader()
            writer.writerows(split_rows)
        summary.append({"seed": seed, "split_file": str(output_path), **split_summary})

    return summary


license_rows = read_license_rows()
prompts = load_prompts()
eligible_ids, manifest_rows = build_manifest(license_rows, prompts)
split_summary = write_splits(eligible_ids)
print(
    json.dumps(
        {
            "status": "metadata_only_candidate_splits_created",
            "source_id_count": len(eligible_ids),
            "image_manifest_rows": len(manifest_rows),
            "split_seed_counts": split_summary,
            "metadata_downloaded": str(PROMPTS_PATH),
            "photos_downloaded": 0,
            "candidate_manifest": str(MANIFEST_PATH),
        },
        indent=2,
    )
)
