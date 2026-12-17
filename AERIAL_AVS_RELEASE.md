# Aerial-AVS manuscript pipeline snapshot

This repository preserves the earlier Aerial-AVS code. The files under `operations/v42`, `operations/v47` and `operations/gridnet_strict_20260924`, together with `scripts/export_aerial_avs_qwen_autovoc_qfe_preds.py` and `scripts/v28_s9_anchors.py`, provide the research-code snapshot and fixed-class evaluation primitives used by the manuscript pipeline. They cover RAM++ discovery, support-based ordering, SAM 3 point and region inference, and the frozen UAV evaluation rule.

These scripts are not yet a self-contained one-command reproduction: some paths and dependencies are specific to the original server. The UAVScenes dataset, calibration and label files, external Recognize Anything and SAM 3 sources and checkpoints, and frozen name-mapping artifacts are not included. They must be obtained under their own licenses. A checkpoint or an upstream project is not redistributed by this repository. No claim of bitwise reproduction is made for a different environment.

The fixed-class evaluator pools raw point counts into a fixed 18-class confusion matrix, treating unknown predictions as errors. The earlier committed research package and scripts remain in place. Additional complete-manifest inference results and provenance are being checked before any full-population result is published here.
