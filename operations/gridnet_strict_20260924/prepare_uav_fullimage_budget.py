#!/usr/bin/env python3
"""Freeze a UAV full-image-only candidate discovery control."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_tsv(path: Path) -> list[dict[str, str]]:
    return list(csv.DictReader(path.open(encoding="utf-8"), delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--chunk-root", type=Path, required=True)
    parser.add_argument("--ram-json", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    rows = read_tsv(args.manifest)
    records: dict[str, dict[str, object]] = {}
    for path in sorted(args.chunk_root.glob("*/ram.json")) + args.ram_json:
        for record in json.loads(path.read_text())["records"]:
            frame = record["frame_spec"]
            if frame in records:
                raise RuntimeError(f"Duplicate RAM record: {frame}")
            records[frame] = record
    missing = [row["frame_spec"] for row in rows if row["frame_spec"] not in records]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} RAM records")

    if args.limit and len(rows) > args.limit:
        by_sequence: dict[str, list[dict[str, str]]] = {}
        for row in rows:
            by_sequence.setdefault(row["sequence"], []).append(row)
        chosen = []
        sequences = sorted(by_sequence)
        for index, sequence in enumerate(sequences):
            quota = args.limit // len(sequences) + (index < args.limit % len(sequences))
            group = by_sequence[sequence]
            if quota == 1:
                chosen.append(group[len(group) // 2])
            elif quota > 1:
                chosen.extend(group[round(i * (len(group) - 1) / (quota - 1))] for i in range(quota))
        order = {row["frame_spec"]: index for index, row in enumerate(rows)}
        rows = sorted(chosen, key=lambda row: order[row["frame_spec"]])

    selected = []
    lengths = []
    for row in rows:
        variants = records[row["frame_spec"]]["variants"]
        full_order = list(dict.fromkeys(variants["ram_full"]))
        selected.append({
            "frame_spec": row["frame_spec"],
            "sequence": row["sequence"],
            "pool": full_order,
            "support_order": full_order,
        })
        lengths.append(len(full_order))
    payload = {
        "protocol": {
            "semantic_labels_read": False,
            "candidate_source": "RAM++ full image only",
            "candidate_order": "frozen RAM++ full-image output order",
            "budgets": [8, 16, 24, 32],
            "downstream": "same SAM3 point and point-region paths as multiscale budget control",
            "purpose": "isolate full-image versus multiscale category discovery",
        },
        "records": selected,
        "frames": len(selected),
        "mean_full_image_terms": sum(lengths) / len(lengths),
    }
    (args.output / "discovery.json").write_text(json.dumps(payload, indent=2))
    write_tsv(args.output / "evaluation.tsv", rows)
    write_tsv(args.output / "rank0.tsv", rows[0::2])
    write_tsv(args.output / "rank1.tsv", rows[1::2])
    complete = {
        "complete": True,
        "frames": len(rows),
        "rank0": len(rows[0::2]),
        "rank1": len(rows[1::2]),
        "mean_full_image_terms": payload["mean_full_image_terms"],
        "selection": "sequence-stratified evenly spaced pilot" if args.limit else "full frozen manifest",
    }
    (args.output / "complete.json").write_text(json.dumps(complete, indent=2))
    print(json.dumps(complete, indent=2))


if __name__ == "__main__":
    main()
