#!/usr/bin/env python3
"""Evaluate nested support-selector budgets on the frozen UAV full set."""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path("/home/work/research/aerial_avs")
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "operations/v47")]
from evaluate_v47_protocol_sensitivity import confusion, scores  # noqa: E402
from v28_s9_anchors import anchors  # noqa: E402

BUDGETS = (8, 16, 24, 32)
STATE: dict[str, object] = {}


def init_worker(prediction: str, mapper: str) -> None:
    STATE["prediction"] = Path(prediction)
    records = json.loads(Path(mapper).read_text())["mapping"]
    fixed = anchors()
    STATE["mapping"] = {term: int(fixed[term]) if term in fixed else int(record.get("class_id", 0))
                        for term, record in records.items()}
    STATE["mapping"].update({term: int(class_id) for term, class_id in fixed.items()})


def load_gt(path: str) -> np.ndarray:
    values = np.loadtxt(path, dtype=np.int64)
    return values[:, -1] if values.ndim > 1 else values


def evaluate_rows(rows: list[dict[str, str]]):
    total = defaultdict(lambda: np.zeros((18, 19), dtype=np.int64))
    sequence = defaultdict(lambda: np.zeros((18, 19), dtype=np.int64))
    area = defaultdict(lambda: np.zeros((18, 19), dtype=np.int64))
    meta = defaultdict(int)
    for row in rows:
        stem = row["sequence"] + "__" + Path(row["lidar_filename"]).stem
        gt = load_gt(row["lidar_label_id_path"])
        with np.load(STATE["prediction"] / f"{stem}.npz", allow_pickle=False) as data:
            for budget in BUDGETS:
                terms = data[f"k{budget}_terms"].astype(str).tolist()
                ids = np.asarray([STATE["mapping"].get(term, 0) for term in terms], dtype=np.int64)
                for evidence in ("point", "blend"):
                    method = f"k{budget}_{evidence}"
                    raw = data[method].astype(np.int64)
                    prediction = np.zeros(raw.shape, dtype=np.int64)
                    valid = (raw >= 0) & (raw < len(ids))
                    prediction[valid] = ids[raw[valid]]
                    cm = confusion(gt, prediction)
                    total[method] += cm
                    sequence[(method, row["sequence"])] += cm
                    area[(method, row["macro_area"])] += cm
                    meta[(method, "terms")] += len(terms)
                    meta[(method, "frames")] += 1
    return dict(total), dict(sequence), dict(area), dict(meta)


def merge(parts):
    total = defaultdict(lambda: np.zeros((18, 19), dtype=np.int64))
    sequence = defaultdict(lambda: np.zeros((18, 19), dtype=np.int64))
    area = defaultdict(lambda: np.zeros((18, 19), dtype=np.int64))
    meta = defaultdict(int)
    for part_total, part_sequence, part_area, part_meta in parts:
        for key, value in part_total.items(): total[key] += value
        for key, value in part_sequence.items(): sequence[key] += value
        for key, value in part_area.items(): area[key] += value
        for key, value in part_meta.items(): meta[key] += value
    return total, sequence, area, meta


def bootstrap(sequence, sequence_to_area, first, second, draws=10_000):
    rng = np.random.default_rng(20260925)
    by_area = defaultdict(list)
    for name, area_name in sequence_to_area.items():
        by_area[area_name].append(name)
    delta = np.empty(draws)
    for draw in range(draws):
        left = np.zeros((18, 19), dtype=np.int64)
        right = np.zeros((18, 19), dtype=np.int64)
        for names in by_area.values():
            for selected in rng.choice(names, len(names), replace=True):
                left += sequence[(first, selected)]
                right += sequence[(second, selected)]
        delta[draw] = scores(left)["mIoU"] - scores(right)["mIoU"]
    return {
        "first": first,
        "second": second,
        "CI95_low": float(np.quantile(delta, 0.025)),
        "CI95_high": float(np.quantile(delta, 0.975)),
        "probability_first_better": float((delta > 0).mean()),
        "draws": draws,
        "unit": "sequence stratified by macro area",
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--mapper", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(args.manifest.open(encoding="utf-8"), delimiter="\t"))
    chunks = [rows[index::args.workers] for index in range(args.workers)]
    with mp.get_context("fork").Pool(args.workers, initializer=init_worker,
                                      initargs=(str(args.prediction), str(args.mapper))) as pool:
        total, sequence, area, meta = merge(pool.map(evaluate_rows, chunks))
    methods = [f"k{budget}_{evidence}" for budget in BUDGETS for evidence in ("point", "blend")]
    summary = [{"method": method, **scores(total[method]),
                "frames": meta[(method, "frames")],
                "mean_terms_per_frame": meta[(method, "terms")] / meta[(method, "frames")]}
               for method in methods]
    areas = sorted(set(row["macro_area"] for row in rows))
    per_area = [{"method": method, "area": name, **scores(area[(method, name)])}
                for method in methods for name in areas]
    sequence_to_area = {row["sequence"]: row["macro_area"] for row in rows}
    comparisons = []
    for first, second in (("k16_blend", "k8_blend"),
                          ("k24_blend", "k16_blend"),
                          ("k32_blend", "k24_blend"),
                          ("k32_blend", "k32_point")):
        comparison = bootstrap(sequence, sequence_to_area, first, second)
        comparison["observed_delta_mIoU_pp"] = (
            scores(total[first])["mIoU"] - scores(total[second])["mIoU"]
        )
        comparisons.append(comparison)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "per_area.csv", per_area)
    write_csv(args.output / "paired_sequence_bootstrap.csv", comparisons)
    np.savez_compressed(args.output / "confusions.npz", **total)
    payload = {"complete": True, "frames": len(rows), "budgets": list(BUDGETS),
               "nested_support_order": True, "shared_sam3_maps_per_frame": True,
               "summary": summary, "comparisons": comparisons}
    (args.output / "complete.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
