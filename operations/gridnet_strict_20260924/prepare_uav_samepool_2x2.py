#!/usr/bin/env python3
"""Freeze a same-candidate-pool, same-budget UAV vocabulary comparison."""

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
        writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--chunk-root", type=Path, required=True)
    parser.add_argument(
        "--ram-json",
        type=Path,
        action="append",
        default=[],
        help="Additional RAM++ result JSON; may be repeated.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=24)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = read_tsv(args.manifest)
    records = {}
    ram_paths = sorted(args.chunk_root.glob("*/ram.json")) + args.ram_json
    if not ram_paths:
        raise RuntimeError("No RAM++ result files found")
    for path in ram_paths:
        for record in json.loads(path.read_text())["records"]:
            frame = record["frame_spec"]
            if frame in records:
                raise RuntimeError(f"Duplicate RAM record: {frame}")
            records[frame] = record
    missing_rows = [row for row in rows if row["frame_spec"] not in records]
    if missing_rows and not args.allow_missing:
        raise RuntimeError(f"Missing {len(missing_rows)} RAM records")
    rows = [row for row in rows if row["frame_spec"] in records]
    if args.limit and len(rows) > args.limit:
        by_sequence = {}
        for row in rows:
            by_sequence.setdefault(row["sequence"], []).append(row)
        chosen = []
        sequences = sorted(by_sequence)
        for sequence_index, sequence in enumerate(sequences):
            quota = args.limit // len(sequences) + (sequence_index < args.limit % len(sequences))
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
        record = records[row["frame_spec"]]
        variants = record["variants"]
        pool = list(dict.fromkeys(variants["ram_multiscale_union"]))
        kcot = list(dict.fromkeys(variants["ram_kcot_top24"]))
        full = set(variants["ram_full"])
        g2 = set(variants["ram_full_g2_union"])
        cross = set(variants["ram_crossscale_consensus"])
        expected = min(args.budget, len(pool))
        if len(kcot) != expected or not set(kcot).issubset(pool):
            raise RuntimeError(f"KCOT pool/budget mismatch: {row['frame_spec']}")
        # A deliberately simple label-free baseline: rank the exact same union
        # pool by support across full, g2 and cross-scale evidence groups.
        support_order = sorted(
            pool,
            key=lambda term: (-(3 * (term in full) + 1 * (term in g2) + 2 * (term in cross)), term),
        )
        support = support_order[:expected]
        if len(support) != len(kcot) or not set(support).issubset(pool):
            raise RuntimeError(f"Support pool/budget mismatch: {row['frame_spec']}")
        selected.append({
            "frame_spec": row["frame_spec"],
            "sequence": row["sequence"],
            "pool": pool,
            "support_order": support_order,
            "support_top24": support,
            "kcot_top24": kcot,
        })
        lengths.append(expected)
    payload = {
        "protocol": {
            "semantic_labels_read": False,
            "candidate_pool": "RAM++ multiscale union, identical for both selectors",
            "budget": args.budget,
            "budget_rule": "min(24, candidate pool size), identical per frame",
            "support_selector": "3*full + 1*g2 + 2*cross-scale presence; lexical fixed tie break",
            "kcot_selector": "existing frozen unbalanced transport ranking",
            "purpose": "same-pool same-budget selector x point/region-blend 2x2 attribution",
        },
        "records": selected,
        "frames": len(selected),
        "mean_budget": sum(lengths) / len(lengths),
        "frames_below_budget": sum(length < args.budget for length in lengths),
    }
    (args.output / "discovery.json").write_text(json.dumps(payload, indent=2))
    write_tsv(args.output / "evaluation.tsv", rows)
    write_tsv(args.output / "rank0.tsv", rows[0::2])
    write_tsv(args.output / "rank1.tsv", rows[1::2])
    if missing_rows:
        write_tsv(args.output / "missing_ram_records.tsv", missing_rows)
        write_tsv(args.output / "missing_ram_rank0.tsv", missing_rows[0::2])
        write_tsv(args.output / "missing_ram_rank1.tsv", missing_rows[1::2])
    (args.output / "complete.json").write_text(json.dumps({
        "complete": True, "frames": len(rows), "records": len(selected),
        "rank0": len(rows[0::2]), "rank1": len(rows[1::2]),
        "mean_budget": payload["mean_budget"],
        "frames_below_budget": payload["frames_below_budget"],
        "available_ram_records": len(records),
        "missing_ram_records_in_full_manifest": len(missing_rows),
        "selection": "sequence-stratified evenly spaced pilot" if args.limit else "all available records",
    }, indent=2))
    print(json.dumps(json.loads((args.output / "complete.json").read_text()), indent=2))


if __name__ == "__main__":
    main()
