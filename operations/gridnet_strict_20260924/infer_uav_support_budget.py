#!/usr/bin/env python3
"""Full UAV support-selector prompt-budget control using shared SAM3 maps."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


BUDGETS = (8, 16, 24, 32)


def atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--discovery", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--rank", type=int, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(args.root), str(args.root / "scripts"), str(args.source)]
    from export_aerial_avs_qwen_autovoc_qfe_preds import load_frame_nogt
    from ablate_superpoint_evidence_uavscenes import build_class_score_maps, point_logits_from_maps
    from search_aerial_avs_innovations import build_evidence_variants
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    rows = list(csv.DictReader(args.manifest.open(encoding="utf-8"), delimiter="\t"))
    payload = json.loads(args.discovery.read_text())
    records = {record["frame_spec"]: record for record in payload["records"]}
    torch.set_num_threads(4)
    model = build_sam3_image_model(
        bpe_path=str(args.source / "sam3/assets/bpe_simple_vocab_16e6.txt.gz"),
        checkpoint_path=str(args.source / "weights/sam3/sam3.pt"), device="cuda")
    processor = Sam3Processor(model, confidence_threshold=0.1, device="cuda")
    started = time.monotonic()
    complete = 0
    for row in rows:
        stem = row["sequence"] + "__" + Path(row["lidar_filename"]).stem
        destination = args.output / "predictions" / f"{stem}.npz"
        if destination.is_file():
            with np.load(destination, allow_pickle=False) as data:
                if str(data["frame_spec"]) != row["frame_spec"]:
                    raise RuntimeError(f"Identity mismatch: {destination}")
            complete += 1
            continue
        record = records[row["frame_spec"]]
        query_terms = record["support_order"][:min(max(BUDGETS), len(record["support_order"]))]
        seed = int(hashlib.sha256(row["frame_spec"].encode()).hexdigest()[:8], 16)
        torch.manual_seed(seed)
        np.random.seed(seed)
        frame = load_frame_nogt(
            Path("/home/work/research/datasets/UAVScenes/extracted"),
            row["sequence"], int(row["frame_index"]), 1200)
        if frame["lidar_filename"] != row["lidar_filename"]:
            raise RuntimeError(f"LiDAR identity mismatch: {row['frame_spec']}")
        maps = build_class_score_maps(processor, frame["image"], [(term, [term]) for term in query_terms])
        point_score = point_logits_from_maps(maps, frame["point_uv"], frame["point_valid"]).float().cpu().clamp_min(0)
        region_score = build_evidence_variants(maps, frame)["spfe_quantile"].float().cpu().clamp_min(0)
        region_score = region_score[frame["superpoint"]]
        visible = frame["point_valid"].numpy().copy()
        arrays = {
            "frame_spec": np.asarray(row["frame_spec"]),
            "projected": visible,
            "pool_size": np.asarray(len(record["pool"]), np.int16),
        }
        for budget in BUDGETS:
            terms = query_terms[:min(budget, len(query_terms))]
            arrays[f"k{budget}_terms"] = np.asarray(terms, dtype=str)
            if not terms:
                arrays[f"k{budget}_point"] = np.full(frame["num_points"], -1, dtype=np.int16)
                arrays[f"k{budget}_blend"] = np.full(frame["num_points"], -1, dtype=np.int16)
                continue
            point = point_score[:, :len(terms)]
            region = region_score[:, :len(terms)]
            accepted = visible & (point.max(1).values.numpy() > 0)
            for evidence, score in (("point", point), ("blend", 0.5 * (point + region))):
                prediction = score.argmax(1).numpy().astype(np.int16)
                prediction[~accepted] = -1
                arrays[f"k{budget}_{evidence}"] = prediction
        atomic_npz(destination, **arrays)
        complete += 1
        if complete % 20 == 0 or complete == len(rows):
            elapsed = time.monotonic() - started
            print(json.dumps({"rank": args.rank, "completed": complete, "total": len(rows),
                              "seconds": elapsed, "seconds_per_frame": elapsed / complete,
                              "peak_gpu_GiB": torch.cuda.max_memory_allocated() / 2**30}), flush=True)
        del maps, point_score, region_score
        torch.cuda.empty_cache()
    marker = {"complete": True, "rank": args.rank, "frames": len(rows),
              "seconds": time.monotonic() - started, "budgets": list(BUDGETS),
              "shared_maps_for_nested_budgets": True, "semantic_labels_read": False,
              "peak_gpu_GiB": torch.cuda.max_memory_allocated() / 2**30}
    (args.output / f"complete_rank{args.rank}.json").write_text(json.dumps(marker, indent=2))


if __name__ == "__main__":
    main()
