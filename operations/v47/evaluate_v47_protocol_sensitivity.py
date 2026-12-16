#!/usr/bin/env python3
"""Fixed-class UAV evaluation primitives used by the Aerial-AVS pipeline."""

import numpy as np
from nltk.corpus import wordnet as wn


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
