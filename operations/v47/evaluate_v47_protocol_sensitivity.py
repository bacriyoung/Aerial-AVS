#!/usr/bin/env python3
"""Audit defensible Geo-AVS evaluation protocols on the frozen C1000 set."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from nltk.corpus import wordnet as wn


ROOT = Path("/home/work/research/geo_avs")
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from v28_s9_anchors import anchors  # noqa: E402


IDS = np.array([1, 2, 3, 4, 5, 6, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 24])
NAMES = [
    "roof", "dirt_motor_road", "paved_motor_road", "river", "pool", "bridge",
    "container", "airstrip", "traffic_barrier", "green_field", "wild_field",
    "solar_board", "umbrella", "transparent_roof", "car_park", "paved_walk",
    "sedan", "truck",
]
ID_TO_INDEX = {int(class_id): index for index, class_id in enumerate(IDS)}

# A task-motivated navigation taxonomy. It is fixed before evaluation and is
# reported only as a coarse-grained companion metric, never as mIoU-18.
COARSE_NAMES = [
    "building_structure", "transport_surface", "water", "static_object",
    "vegetation", "small_structure", "vehicle",
]
FINE_TO_COARSE = np.array([
    0, 1, 1, 2, 2, 0, 3, 1, 3, 4, 4, 5, 5, 0, 1, 1, 6, 6,
], dtype=np.int64)

SYNSETS = [
    "roof.n.01", "road.n.01", "road.n.01", "river.n.01", "swimming_pool.n.01",
    "bridge.n.01", "container.n.01", "airstrip.n.01", "barrier.n.01",
    "field.n.01", "field.n.01", "solar_array.n.01", "umbrella.n.01",
    "roof.n.01", "parking_lot.n.01", "walk.n.05", "sedan.n.01", "truck.n.01",
]


def wordnet_similarity():
    synsets = [wn.synset(name) for name in SYNSETS]
    matrix = np.zeros((len(synsets), len(synsets)), dtype=np.float64)
    for pred, left in enumerate(synsets):
        for gt, right in enumerate(synsets):
            value = left.path_similarity(right)
            matrix[pred, gt] = 0.0 if value is None else float(value)
    np.fill_diagonal(matrix, 1.0)
    return matrix


WORDNET_SIMILARITY = wordnet_similarity()


def load_gt(path):
    gt = np.loadtxt(path, dtype=np.int64)
    return gt[:, -1] if gt.ndim > 1 else gt


def to_fine_index(values):
    lut = np.full(256, -1, dtype=np.int64)
    lut[IDS] = np.arange(len(IDS))
    out = np.full(values.shape, -1, dtype=np.int64)
    valid = (values >= 0) & (values < len(lut))
    out[valid] = lut[values[valid]]
    return out


def confusion(gt_ids, pred_ids, projected=None, coarse=False):
    gt = to_fine_index(gt_ids)
    pred = to_fine_index(pred_ids)
    keep = gt >= 0
    if projected is not None:
        keep &= projected
    gt = gt[keep]
    pred = pred[keep]
    if coarse:
        gt = FINE_TO_COARSE[gt]
        mapped = pred >= 0
        pred[mapped] = FINE_TO_COARSE[pred[mapped]]
        classes = len(COARSE_NAMES)
    else:
        classes = len(NAMES)
    pred[pred < 0] = classes
    return np.bincount(gt * (classes + 1) + pred, minlength=classes * (classes + 1)).reshape(classes, classes + 1)


def scores(cm):
    classes = cm.shape[0]
    gt = cm.sum(1)
    pred = cm[:, :classes].sum(0)
    tp = np.diag(cm[:, :classes])
    union = gt + pred - tp
    iou = np.divide(tp, union, out=np.zeros(classes), where=union > 0)
    acc = np.divide(tp, gt, out=np.zeros(classes), where=gt > 0)
    result = {
        "mIoU": float(iou.mean() * 100),
        "mAcc": float(acc.mean() * 100),
        "OA": float(tp.sum() / max(gt.sum(), 1) * 100),
        "mapped_coverage": float(pred.sum() / max(gt.sum(), 1) * 100),
        "points": int(gt.sum()),
    }
    if classes == 18:
        # Official Open-mIoU redistributes semantically related mistakes into
        # soft true positives. Unknown predictions remain false negatives here.
        known = cm[:, :classes].astype(np.float64)
        soft_tp = np.sum(known * WORDNET_SIMILARITY.T, axis=1)
        residual = known * (1.0 - WORDNET_SIMILARITY.T)
        soft_gt = soft_tp + residual.sum(1) + cm[:, classes]
        soft_pred = soft_tp + residual.sum(0)
        soft_union = soft_gt + soft_pred - soft_tp
        soft_iou = np.divide(soft_tp, soft_union, out=np.zeros(classes), where=soft_union > 0)
        result["Open_mIoU_WordNet"] = float(soft_iou.mean() * 100)
    return result


def frozen_mapper():
    rr = json.loads((ROOT / "results/geo_avs_v42/q200/rr50.json").read_text())["mapping"]
    fixed = anchors()

    def mapping(term):
        if term in fixed:
            return int(fixed[term])
        return int(rr.get(term, {"class_id": 0})["class_id"])

    return mapping


def candidate_mapper(mode):
    records = json.loads(
        (ROOT / "results/geo_avs_v43/midterm_20260916/mapper_rr50.json").read_text()
    )["mapping"]
    fixed = anchors()
    mapping = {}
    for term, record in records.items():
        if term in fixed:
            mapping[term] = int(fixed[term])
        elif int(record.get("class_id", 0)) != 0:
            mapping[term] = int(record["class_id"])
        elif record.get("candidates"):
            if mode == "reranker_top1":
                chosen = record["candidates"][0]
            elif mode == "retrieval_top1":
                chosen = max(record["candidates"], key=lambda item: item["retrieval_score"])
            else:
                raise ValueError(mode)
            mapping[term] = int(chosen["class_id"])
        else:
            mapping[term] = 0
    return mapping


def learn_term_mapper(rows, prediction_dir, terms_key="unfiltered_terms", raw_key="unfiltered_blend"):
    counts = defaultdict(lambda: np.zeros(len(IDS), dtype=np.int64))
    for row in rows:
        stem = row["sequence"] + "__" + Path(row["lidar_filename"]).stem
        gt_ids = load_gt(row["lidar_label_id_path"])
        gt = to_fine_index(gt_ids)
        with np.load(prediction_dir / f"{stem}.npz", allow_pickle=False) as z:
            terms = z[terms_key].astype(str).tolist()
            raw = z[raw_key].astype(np.int64)
        keep = (gt >= 0) & (raw >= 0) & (raw < len(terms))
        for term_index, term in enumerate(terms):
            mask = keep & (raw == term_index)
            if mask.any():
                counts[term] += np.bincount(gt[mask], minlength=len(IDS))
    fallback = frozen_mapper()
    mapping = {}
    for term, values in counts.items():
        mapping[term] = int(IDS[int(values.argmax())]) if values.sum() else fallback(term)
    return mapping, counts


def evaluate(rows, term_mapping, protocol):
    cms = {
        "strict18_all": np.zeros((18, 19), dtype=np.int64),
        "strict18_visible": np.zeros((18, 19), dtype=np.int64),
        "coarse7_all": np.zeros((7, 8), dtype=np.int64),
        "coarse7_visible": np.zeros((7, 8), dtype=np.int64),
    }
    fallback = frozen_mapper()
    for index, row in enumerate(rows, 1):
        stem = row["sequence"] + "__" + Path(row["lidar_filename"]).stem
        gt = load_gt(row["lidar_label_id_path"])
        with np.load(ROOT / "results/geo_avs_v43/main/predictions" / f"{stem}.npz", allow_pickle=False) as z:
            terms = z["unfiltered_terms"].astype(str).tolist()
            raw = z["unfiltered_blend"].astype(np.int64)
            projected = z["projected"].astype(bool)
        ids = np.asarray([term_mapping.get(term, fallback(term)) for term in terms], dtype=np.int64)
        pred = np.zeros(raw.shape, dtype=np.int64)
        valid = (raw >= 0) & (raw < len(ids))
        pred[valid] = ids[raw[valid]]
        cms["strict18_all"] += confusion(gt, pred)
        cms["strict18_visible"] += confusion(gt, pred, projected=projected)
        cms["coarse7_all"] += confusion(gt, pred, coarse=True)
        cms["coarse7_visible"] += confusion(gt, pred, projected=projected, coarse=True)
        if index % 100 == 0:
            print(protocol, index, len(rows), flush=True)
    return {name: scores(cm) for name, cm in cms.items()}


def read_tsv(path):
    return list(csv.DictReader(path.open(encoding="utf-8"), delimiter="\t"))


def main():
    out = ROOT / "results/geo_avs_v47_protocol_sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    q200 = read_tsv(ROOT / "results/geo_avs_v36_mapping_comparison/manifest.tsv")
    c1000 = read_tsv(ROOT / "results/geo_avs_v46_c1000/manifest.tsv")
    frozen = frozen_mapper()
    term_payload = json.loads((ROOT / "results/geo_avs_v43/midterm_20260916/all_terms.json").read_text())
    all_terms = term_payload.get("unique_terms", term_payload) if isinstance(term_payload, dict) else term_payload
    semantic = {term: frozen(term) for term in all_terms}
    calibrated, calibration_counts = learn_term_mapper(
        q200, ROOT / "results/geo_avs_v42/sam3_q200/predictions",
        terms_key="kcot_top24__terms", raw_key="kcot_top24__blend")
    oracle, oracle_counts = learn_term_mapper(
        c1000, ROOT / "results/geo_avs_v43/main/predictions")
    forced_reranker = candidate_mapper("reranker_top1")
    forced_retrieval = candidate_mapper("retrieval_top1")
    payload = {
        "frozen_label_free_semantic_mapper": evaluate(c1000, semantic, "frozen"),
        "label_free_forced_reranker_top1": evaluate(c1000, forced_reranker, "force-reranker"),
        "label_free_forced_retrieval_top1": evaluate(c1000, forced_retrieval, "force-retrieval"),
        "q200_200frame_calibrated_mapper": evaluate(c1000, calibrated, "q200-calibrated"),
        "c1000_test_oracle_diagnostic_only": evaluate(c1000, oracle, "test-oracle"),
        "notes": {
            "strict18_all": "Primary closed-set companion metric; all valid points, unknowns are errors.",
            "strict18_visible": "Diagnostic on points visible to the paired camera; not a full-scene main metric.",
            "coarse7_all": "Predefined UAV navigation superclasses; companion metric, not interchangeable with mIoU-18.",
            "q200_calibrated": "Uses labels from 200 development frames; a label-efficient diagnostic, not annotation-free.",
            "test_oracle": "Uses C1000 labels to estimate the vocabulary-mapping ceiling; never a method result.",
        },
        "coarse_classes": COARSE_NAMES,
        "fine_to_coarse": dict(zip(NAMES, [COARSE_NAMES[i] for i in FINE_TO_COARSE])),
        "q200_terms_calibrated": len(calibration_counts),
        "c1000_terms_oracle": len(oracle_counts),
    }
    (out / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out / "q200_calibrated_mapping.json").write_text(json.dumps(calibrated, indent=2), encoding="utf-8")
    (out / "test_oracle_mapping_diagnostic.json").write_text(json.dumps(oracle, indent=2), encoding="utf-8")
    (out / "forced_reranker_mapping.json").write_text(json.dumps(forced_reranker, indent=2), encoding="utf-8")
    (out / "forced_retrieval_mapping.json").write_text(json.dumps(forced_retrieval, indent=2), encoding="utf-8")
    rows = []
    for protocol, values in payload.items():
        if not isinstance(values, dict) or protocol in {"notes", "fine_to_coarse"}:
            continue
        for scope, metric in values.items():
            if isinstance(metric, dict) and "mIoU" in metric:
                rows.append({"mapping_protocol": protocol, "evaluation_scope": scope, **metric})
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
