import concurrent.futures
import csv
import hashlib
import json
import os
import threading
import time
import urllib.request
from pathlib import Path

from PIL import Image


MANIFEST_CANDIDATE = Path("data/data_manifest_candidates.csv")
FINAL_MANIFEST = Path("data/data_manifest.csv")
EVENT_LOG = Path("reports/data_download/download-events.jsonl")
SUMMARY_PATH = Path("reports/data_download/download-summary.json")
DATA_DIR = Path(
    os.environ.get(
        "COCOXGEN_DATA_DIR",
        str(Path(os.environ["LOCALAPPDATA"]) / "cocoxgen-course-data"),
    )
)
MAX_TOTAL_BYTES = 1200 * 1024**2
MAX_IMAGE_BYTES = 5 * 1024**2
MAX_SECONDS = 90 * 60
MAX_WORKERS = 8
REQUEST_TIMEOUT = 30
PILOT_LICENSES_EXCLUDED = {3, 6}

event_lock = threading.Lock()
bytes_lock = threading.Lock()
progress_lock = threading.Lock()
started = time.monotonic()
downloaded_bytes = 0
completed_count = 0
failure_rows = []


def load_candidate_rows():
    with MANIFEST_CANDIDATE.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 3750:
        raise SystemExit(f"expected 3750 candidate images, found {len(rows)}")
    source_ids = {int(row["source_id"]) for row in rows}
    if len(source_ids) != 750:
        raise SystemExit(f"expected 750 source IDs, found {len(source_ids)}")
    if any(int(row["license_id"]) in PILOT_LICENSES_EXCLUDED for row in rows):
        raise SystemExit("candidate manifest contains a NoDerivs license ID")
    if any(row["operational_status"] != "candidate_non_ND_metadata_only" for row in rows):
        raise SystemExit("candidate manifest status is unexpected")
    return rows


def image_destination(row):
    source_id = int(row["source_id"])
    pipeline = row["pipeline"]
    prompt_type = row["prompt_type"]
    suffix = "jpg" if row["format"] == "JPEG" else "png"
    if pipeline == "coco":
        filename = f"{source_id}-coco.{suffix}"
    else:
        filename = f"{source_id}-{pipeline}-{prompt_type}.{suffix}"
    return DATA_DIR / "images" / str(source_id) / filename


def validate_image(image_path, row):
    with Image.open(image_path) as image:
        image.verify()
    with Image.open(image_path) as image:
        actual = (image.width, image.height, image.format)
    expected = (int(row["width"]), int(row["height"]), row["format"])
    if actual != expected:
        raise ValueError(f"image metadata mismatch: expected {expected}, got {actual}")


def record_event(event):
    EVENT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with event_lock:
        with EVENT_LOG.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")


def download_one(row):
    global downloaded_bytes, completed_count
    if time.monotonic() - started >= MAX_SECONDS:
        raise TimeoutError("90-minute overall download budget exceeded")

    image_path = image_destination(row)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    status = "downloaded"
    content = None

    if image_path.exists():
        validate_image(image_path, row)
        content = image_path.read_bytes()
        status = "resumed_existing"
    else:
        last_error = None
        for attempt in range(2):
            try:
                request = urllib.request.Request(
                    row["url"],
                    headers={"User-Agent": "COCOXGEN-course-research/1.0"},
                )
                with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
                    content = response.read(MAX_IMAGE_BYTES + 1)
                if len(content) > MAX_IMAGE_BYTES:
                    raise ValueError("image exceeds the 5 MiB per-file limit")
                validate_payload = image_path.with_suffix(image_path.suffix + ".part")
                validate_payload.write_bytes(content)
                try:
                    validate_image(validate_payload, row)
                finally:
                    validate_payload.unlink(missing_ok=True)
                with bytes_lock:
                    if downloaded_bytes + len(content) > MAX_TOTAL_BYTES:
                        raise ValueError("1,200 MiB total download cap exceeded")
                    downloaded_bytes += len(content)
                temp_path = image_path.with_suffix(image_path.suffix + ".tmp")
                temp_path.write_bytes(content)
                os.replace(temp_path, image_path)
                break
            except Exception as exc:
                last_error = exc
                if attempt == 1:
                    raise RuntimeError(f"download failed: {last_error}") from exc
                time.sleep(1)

    validate_image(image_path, row)
    digest = hashlib.sha256(content).hexdigest()
    row_out = dict(row)
    row_out["sha256"] = digest
    row_out["bytes"] = len(content)
    row_out["local_path"] = image_path.relative_to(DATA_DIR).as_posix()
    row_out["operational_status"] = "local_noncommercial_course_candidate_non_ND"

    with progress_lock:
        completed_count += 1
        current_count = completed_count
    if current_count % 50 == 0 or current_count == 1:
        print(f"validated {current_count}/3750 images", flush=True)

    record_event(
        {
            "source_id": int(row["source_id"]),
            "pipeline": row["pipeline"],
            "prompt_type": row["prompt_type"],
            "status": status,
            "bytes": len(content),
            "sha256": digest,
        }
    )
    return row_out


rows = load_candidate_rows()
DATA_DIR.mkdir(parents=True, exist_ok=True)
EVENT_LOG.parent.mkdir(parents=True, exist_ok=True)
if EVENT_LOG.exists():
    EVENT_LOG.unlink()

results = []
with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    futures = {executor.submit(download_one, row): row for row in rows}
    for future in concurrent.futures.as_completed(futures):
        try:
            results.append(future.result())
        except Exception as exc:
            row = futures[future]
            failure = {
                "source_id": int(row["source_id"]),
                "pipeline": row["pipeline"],
                "prompt_type": row["prompt_type"],
                "url": row["url"],
                "error": str(exc),
            }
            failure_rows.append(failure)
            record_event({"status": "failed", **failure})
            if len(failure_rows) <= 10:
                print(f"FAILED {failure}", flush=True)

if failure_rows:
    summary = {
        "status": "incomplete",
        "completed_images": len(results),
        "expected_images": len(rows),
        "new_download_bytes": downloaded_bytes,
        "elapsed_seconds": time.monotonic() - started,
        "failures": failure_rows,
        "data_dir": str(DATA_DIR),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    raise SystemExit(f"download stopped with {len(failure_rows)} errors; see {SUMMARY_PATH}")

if len(results) != len(rows):
    raise SystemExit(f"expected {len(rows)} results, got {len(results)}")

FINAL_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
fieldnames = list(dict.fromkeys(results[0].keys()))
with FINAL_MANIFEST.open("w", encoding="utf-8-sig", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)

summary = {
    "status": "complete",
    "source_id_count": len({int(row["source_id"]) for row in results}),
    "image_count": len(results),
    "new_download_bytes": downloaded_bytes,
    "total_manifest_bytes": sum(int(row["bytes"]) for row in results),
    "elapsed_seconds": time.monotonic() - started,
    "workers": MAX_WORKERS,
    "sha256_recorded": True,
    "image_dimensions_and_formats_validated": True,
    "photos_written_inside_project": False,
    "data_dir": str(DATA_DIR),
    "manifest": str(FINAL_MANIFEST),
}
SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
