import csv
import json
import urllib.request
from collections import Counter
from pathlib import Path

from remotezip import RemoteZip


commit = "be9511965170e6e1bccbcdf1c1a49c99f1a6098b"
prompts_url = (
    "https://raw.githubusercontent.com/heikeadel/cocoxgen/"
    f"{commit}/prompts.json"
)
annotation_url = (
    "https://s3.amazonaws.com/images.cocodataset.org/annotations/"
    "annotations_trainval2017.zip"
)
request = urllib.request.Request(
    prompts_url, headers={"User-Agent": "COCOXGEN-course-license-audit/1.0"}
)
with urllib.request.urlopen(request, timeout=30) as response:
    prompt_data = json.loads(response.read(5 * 1024 * 1024))
source_ids = {int(source_id) for source_id in prompt_data}
if len(source_ids) != 1061:
    raise SystemExit(f"expected 1061 COCOXGEN IDs, found {len(source_ids)}")

with RemoteZip(annotation_url, support_suffix_range=False) as archive:
    annotations = json.loads(
        archive.read("annotations/instances_val2017.json")
    )

licenses = {row["id"]: row for row in annotations["licenses"]}
image_rows = {
    row["id"]: row for row in annotations["images"] if row["id"] in source_ids
}
if set(image_rows) != source_ids:
    missing_ids = sorted(source_ids - set(image_rows))
    raise SystemExit(f"COCO annotation IDs missing: {missing_ids[:20]}")

rows = []
counts = Counter()
for source_id in sorted(source_ids):
    image = image_rows[source_id]
    license_row = licenses[image["license"]]
    counts[license_row["id"]] += 1
    rows.append(
        {
            "source_id": source_id,
            "file_name": image["file_name"],
            "license_id": license_row["id"],
            "license_name": license_row["name"],
            "license_url": license_row["url"],
            "coco_url": image.get("coco_url"),
            "flickr_url": image.get("flickr_url"),
        }
    )

output_dir = Path("data/license_audit")
output_dir.mkdir(parents=True, exist_ok=True)
csv_path = output_dir / "cocoxgen_license_metadata.csv"
with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

summary = {
    "cocoxgen_commit": commit,
    "prompt_manifest_url": prompts_url,
    "coco_annotation_url": annotation_url,
    "source_id_count": len(source_ids),
    "matched_annotation_count": len(image_rows),
    "license_counts": [
        {
            "license_id": license_id,
            "license_name": licenses[license_id]["name"],
            "license_url": licenses[license_id]["url"],
            "image_count": count,
        }
        for license_id, count in sorted(counts.items())
    ],
    "metadata_csv": str(csv_path),
    "photos_downloaded": 0,
}
json_path = output_dir / "cocoxgen_license_summary.json"
json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
