#!/usr/bin/env python3
"""Run full RAM++ and retain the complete active candidate score matrix.

This stage never reads semantic labels. It exports several label-free vocabulary
variants and the dense view-to-tag score matrix needed by the downstream audit.

This is a v42 repair of the v25 exporter: v25 computed the matrix but only
wrote selected terms. v42 writes every above-threshold union candidate and its
14-view score/threshold arrays without reading semantic labels.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def clean_term(value: str) -> str:
    return " ".join(str(value).strip().lower().replace("_", " ").split())


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        first = handle.readline()
        handle.seek(0)
        delimiter = "\t" if "\t" in first else ","
        return list(csv.DictReader(handle, delimiter=delimiter))


def crop_grid(image: Image.Image, grid: int, overlap: float) -> list[Image.Image]:
    width, height = image.size
    crops = []
    for row in range(grid):
        for col in range(grid):
            x0 = col * width / grid
            x1 = (col + 1) * width / grid
            y0 = row * height / grid
            y1 = (row + 1) * height / grid
            pad_x = (x1 - x0) * overlap / 2
            pad_y = (y1 - y0) * overlap / 2
            box = (
                max(0, int(round(x0 - pad_x))),
                max(0, int(round(y0 - pad_y))),
                min(width, int(round(x1 + pad_x))),
                min(height, int(round(y1 + pad_y))),
            )
            crops.append(image.crop(box))
    return crops


def ram_probabilities(model, image: torch.Tensor) -> torch.Tensor:
    """The official RAM++ generate_tag forward pass, retaining probabilities."""
    image_embeds = model.image_proj(model.visual_encoder(image))
    image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=image.device)
    image_cls_embeds = F.normalize(image_embeds[:, 0, :], dim=-1)
    descriptions_per_class = int(model.label_embed.shape[0] / model.num_class)
    logits_per_image = model.reweight_scale.exp() * image_cls_embeds @ model.label_embed.t()
    logits_per_image = logits_per_image.view(image.shape[0], -1, descriptions_per_class)
    weights = F.softmax(logits_per_image, dim=2)
    descriptions = model.label_embed.view(-1, descriptions_per_class, 512)
    label_embed = torch.einsum("bcd,cde->bce", weights, descriptions)
    label_embed = F.relu(model.wordvec_proj(label_embed))
    tagging_embed = model.tagging_head(
        encoder_embeds=label_embed,
        encoder_hidden_states=image_embeds,
        encoder_attention_mask=image_atts,
        return_dict=False,
        mode="tagging",
    )
    return torch.sigmoid(model.fc(tagging_embed[0]).squeeze(-1))


def unbalanced_transport(scores: np.ndarray, prior: np.ndarray, epsilon: float = 0.08, tau: float = 0.75) -> np.ndarray:
    """Label-free unbalanced Sinkhorn over views and candidate tags."""
    affinity = np.clip(scores, 1e-5, 1 - 1e-5)
    cost = -np.log(affinity)
    kernel = np.exp(-cost / epsilon) + 1e-12
    source = np.full(scores.shape[0], 1.0 / scores.shape[0], dtype=np.float64)
    target = np.maximum(prior.astype(np.float64), 1e-6)
    target /= target.sum()
    u = np.ones_like(source)
    v = np.ones_like(target)
    for _ in range(80):
        u = np.power(source / np.maximum(kernel @ v, 1e-12), tau)
        v = np.power(target / np.maximum(kernel.T @ u, 1e-12), tau)
    plan = (u[:, None] * kernel) * v[None, :]
    return plan.sum(axis=0)


def indices_to_terms(indices: np.ndarray, tag_list: np.ndarray) -> list[str]:
    return [clean_term(tag_list[int(index)]) for index in indices.tolist()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--ram-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--bert-path",
        type=Path,
        default=Path("/home/work/research/aerial_avs/assets/bert-base-uncased"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dense-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--grids", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--overlap", type=float, default=0.15)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--kcot-topk", type=int, default=24)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.output.exists() or args.dense_dir.exists():
        raise FileExistsError("Refusing to overwrite an existing v42 export")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.dense_dir.mkdir(parents=True)

    sys.path.insert(0, str(args.ram_root))
    from ram import get_transform
    from ram.models import ram_plus

    rows = read_manifest(args.manifest)
    if args.limit:
        rows = rows[: args.limit]
    device = torch.device(args.device)
    transform = get_transform(image_size=args.image_size)
    model = ram_plus(
        pretrained=str(args.checkpoint),
        image_size=args.image_size,
        vit="swin_l",
        text_encoder_type=str(args.bert_path),
    ).eval().to(device)
    thresholds = model.class_threshold.detach().cpu().numpy()
    tag_list = np.asarray(model.tag_list)

    records = []
    all_terms: set[str] = set()
    started = time.time()
    for frame_index, row in enumerate(rows, 1):
        image = Image.open(row["image_path"]).convert("RGB")
        views = [image]
        view_groups = ["full"]
        for grid in args.grids:
            tiles = crop_grid(image, grid, args.overlap)
            views.extend(tiles)
            view_groups.extend([f"g{grid}"] * len(tiles))
        batches = []
        with torch.inference_mode():
            for start in range(0, len(views), args.batch_size):
                tensor = torch.stack([transform(view) for view in views[start : start + args.batch_size]]).to(device)
                batches.append(ram_probabilities(model, tensor).float().cpu().numpy())
        scores = np.concatenate(batches, axis=0)
        active = scores > thresholds[None, :]
        full_idx = np.flatnonzero(active[0])
        g2_rows = [i for i, group in enumerate(view_groups) if group == "g2"]
        g3_rows = [i for i, group in enumerate(view_groups) if group == "g3"]
        g2_idx = np.flatnonzero(active[[0] + g2_rows].any(axis=0))
        all_idx = np.flatnonzero(active.any(axis=0))
        support_count = active[1:].sum(axis=0)
        consensus_idx = np.flatnonzero(active[0] | (support_count >= 2))

        g2_active = active[g2_rows].any(axis=0) if g2_rows else np.zeros_like(active[0])
        g3_active = active[g3_rows].any(axis=0) if g3_rows else np.zeros_like(active[0])
        crossscale_idx = np.flatnonzero(active[0] | (g2_active & g3_active))

        # A crop-only tag must also have weak support in the uncropped frame. This
        # suppresses texture-induced labels while retaining small objects that are
        # below RAM++'s default full-frame decision threshold.
        weak_global = scores[0] > (0.45 * thresholds)
        localglobal_idx = np.flatnonzero(
            active[0] | (weak_global & g2_active & g3_active & (support_count >= 2))
        )

        normalized_excess = np.maximum(
            (scores - thresholds[None, :]) / np.maximum(1.0 - thresholds[None, :], 1e-5),
            0.0,
        )
        support_rank = (
            normalized_excess.max(axis=0)
            + 0.50 * np.clip(scores[0] / np.maximum(thresholds, 1e-5), 0.0, 2.0)
            + 0.15 * np.log1p(support_count)
            + 0.20 * (g2_active & g3_active)
        )
        supported = np.flatnonzero(active[0] | (g2_active & g3_active))
        support_order = supported[np.argsort(-support_rank[supported])]
        support_top_idx = support_order[: min(args.kcot_topk, len(support_order))]

        candidate_idx = all_idx
        if len(candidate_idx):
            candidate_scores = scores[:, candidate_idx]
            prior = np.maximum(candidate_scores.max(axis=0) - thresholds[candidate_idx] + 0.05, 1e-4)
            mass = unbalanced_transport(candidate_scores, prior)
            order = np.argsort(-mass)[: min(args.kcot_topk, len(candidate_idx))]
            kcot_idx = candidate_idx[order]
            kcot_mass = {clean_term(tag_list[int(candidate_idx[i])]): float(mass[i]) for i in order}
        else:
            kcot_idx = candidate_idx
            kcot_mass = {}

        variants = {
            "ram_full": indices_to_terms(full_idx, tag_list),
            "ram_full_g2_union": indices_to_terms(g2_idx, tag_list),
            "ram_multiscale_union": indices_to_terms(all_idx, tag_list),
            "ram_multiscale_consensus": indices_to_terms(consensus_idx, tag_list),
            "ram_crossscale_consensus": indices_to_terms(crossscale_idx, tag_list),
            "ram_localglobal_consensus": indices_to_terms(localglobal_idx, tag_list),
            "ram_support_top24": indices_to_terms(support_top_idx, tag_list),
            "ram_kcot_top24": indices_to_terms(kcot_idx, tag_list),
        }
        for terms in variants.values():
            all_terms.update(terms)
        records.append(
            {
                "sequence": row["sequence"],
                "frame_spec": row["frame_spec"],
                "image_path": row["image_path"],
                "view_groups": view_groups,
                "variants": variants,
                "kcot_mass": kcot_mass,
                "dense_file": f"{frame_index - 1:04d}.npz",
            }
        )
        np.savez_compressed(
            args.dense_dir / f"{frame_index - 1:04d}.npz",
            frame_spec=np.asarray(row["frame_spec"]),
            candidate_indices=candidate_idx.astype(np.int32),
            candidate_terms=np.asarray(indices_to_terms(candidate_idx, tag_list)),
            scores=scores[:, candidate_idx].astype(np.float32),
            thresholds=thresholds[candidate_idx].astype(np.float32),
            view_groups=np.asarray(view_groups),
        )
        if frame_index % 5 == 0 or frame_index == len(rows):
            print(
                json.dumps(
                    {
                        "progress": f"{frame_index}/{len(rows)}",
                        "elapsed_sec": round(time.time() - started, 1),
                        "full_tags": len(full_idx),
                        "union_tags": len(all_idx),
                        "kcot_tags": len(kcot_idx),
                    }
                ),
                flush=True,
            )

    payload = {
        "protocol": {
            "model": "RAM++ Swin-L 14M official full checkpoint",
            "checkpoint": str(args.checkpoint),
            "bert_path": str(args.bert_path),
            "semantic_labels_read": False,
            "image_size": args.image_size,
            "tile_grids": args.grids,
            "tile_overlap": args.overlap,
            "kcot": "label-free unbalanced Sinkhorn view-to-tag allocation",
        },
        "records": records,
    }
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output.parent / "unique_terms.json").write_text(
        json.dumps({"unique_terms": sorted(all_terms)}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"frames": len(records), "unique_terms": len(all_terms), "output": str(args.output)}))


if __name__ == "__main__":
    main()
