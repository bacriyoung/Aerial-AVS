#!/usr/bin/env python3
"""Integrity audit for the full UAV nested support-budget predictions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np


BUDGETS = (8, 16, 24, 32)
STATE: dict[str, object] = {}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def init_worker(prediction: str, discovery: str) -> None:
    STATE["prediction"] = Path(prediction)
    payload = json.loads(Path(discovery).read_text())
    STATE["records"] = {record["frame_spec"]: record for record in payload["records"]}


def verify_row(row: dict[str, str]) -> dict[str, int]:
    stem = row["sequence"] + "__" + Path(row["lidar_filename"]).stem
    path = STATE["prediction"] / f"{stem}.npz"
    if not path.is_file():
        raise RuntimeError(f"Missing prediction: {path}")
    record = STATE["records"][row["frame_spec"]]
    labels = np.loadtxt(row["lidar_label_id_path"], dtype=np.int64)
    point_count = labels.shape[0] if labels.ndim > 1 else labels.size
    order = record["support_order"]
    prior_terms: list[str] = []
    with np.load(path, allow_pickle=False) as data:
        if str(data["frame_spec"]) != row["frame_spec"]:
            raise RuntimeError(f"Frame identity mismatch: {path}")
        if int(data["pool_size"]) != len(record["pool"]):
            raise RuntimeError(f"Pool size mismatch: {path}")
        projected = data["projected"]
        if projected.shape != (point_count,) or projected.dtype != np.bool_:
            raise RuntimeError(f"Projected mask mismatch: {path}")
        for budget in BUDGETS:
            terms = data[f"k{budget}_terms"].astype(str).tolist()
            expected = order[:min(budget, len(order))]
            if terms != expected:
                raise RuntimeError(f"Budget term identity/order mismatch: {path}:k{budget}")
            if prior_terms != terms[:len(prior_terms)]:
                raise RuntimeError(f"Budgets are not nested prefixes: {path}:k{budget}")
            prior_terms = terms
            for evidence in ("point", "blend"):
                values = data[f"k{budget}_{evidence}"]
                if values.shape != (point_count,):
                    raise RuntimeError(f"Prediction point count mismatch: {path}:k{budget}_{evidence}")
                if not np.issubdtype(values.dtype, np.integer):
                    raise RuntimeError(f"Non-integer prediction dtype: {path}:k{budget}_{evidence}")
                if np.any(values < -1) or np.any(values >= len(terms)):
                    raise RuntimeError(f"Word index out of range: {path}:k{budget}_{evidence}")
                if np.any(values[~projected] != -1):
                    raise RuntimeError(f"Unprojected point received a label: {path}:k{budget}_{evidence}")
    return {"points": int(point_count), "projected": int(projected.sum())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--discovery", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--hash-file", type=Path, action="append", default=[])
    args = parser.parse_args()

    rows = list(csv.DictReader(args.manifest.open(encoding="utf-8"), delimiter="\t"))
    stems = [row["sequence"] + "__" + Path(row["lidar_filename"]).stem for row in rows]
    if len(set(row["frame_spec"] for row in rows)) != len(rows):
        raise RuntimeError("Duplicate frame_spec in manifest")
    if len(set(stems)) != len(rows):
        raise RuntimeError("Duplicate prediction stem in manifest")
    files = list(args.prediction.glob("*.npz"))
    if len(files) != len(rows):
        raise RuntimeError(f"Prediction file count mismatch: {len(files)} != {len(rows)}")

    chunksize = max(1, len(rows) // (args.workers * 8))
    with mp.get_context("fork").Pool(
        args.workers,
        initializer=init_worker,
        initargs=(str(args.prediction), str(args.discovery)),
    ) as pool:
        checked = list(pool.imap_unordered(verify_row, rows, chunksize=chunksize))

    markers = {}
    for rank in (0, 1):
        marker = args.prediction.parent / f"complete_rank{rank}.json"
        payload = json.loads(marker.read_text())
        if not payload.get("complete") or int(payload.get("frames", -1)) != 11963:
            raise RuntimeError(f"Invalid completion marker: {marker}")
        markers[f"rank{rank}"] = payload

    payload = {
        "complete": True,
        "frames": len(rows),
        "prediction_files": len(files),
        "unique_frame_specs": len(rows),
        "unique_prediction_stems": len(rows),
        "points": sum(item["points"] for item in checked),
        "projected_points": sum(item["projected"] for item in checked),
        "budgets": list(BUDGETS),
        "checks": [
            "rank completion markers",
            "frame and output identity uniqueness",
            "point count against ground truth file",
            "candidate pool size",
            "support-order prefix identity for every budget",
            "nested budget ordering",
            "integer word-index range for point and blend predictions",
            "unprojected points remain unknown",
        ],
        "markers": markers,
        "sha256": {str(path): sha256(path) for path in args.hash_file},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
