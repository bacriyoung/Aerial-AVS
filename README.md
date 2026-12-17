# Aerial-AVS

**Release status.** The manuscript is titled *Aerial-AVS: Auto-Vocabulary Segmentation of Aerial Point Clouds*. The code below documents the earlier Aerial-AVS research pipeline. The manuscript's zero-shot pipeline uses frozen RAM++ for multi-scale vocabulary discovery and SAM 3 for full-image localization, followed by calibrated point--region fusion without training on target point annotations. The scripts for the exact manuscript configuration and evaluation records are being consolidated; the earlier VLM/QFE pipeline is not a verified end-to-end reproduction of that configuration. The repository URL is `bacriyoung/Aerial-AVS`.


The earlier Aerial-AVS research codebase contains several variants for UAV-oriented auto-vocabulary 3D semantic segmentation. The manuscript uses the zero-shot setting described above.

The repository focuses on a practical bridge between three ideas:

1. Remote-sensing 2D foundation evidence from SegEarth-OV3/SAM3-style models.
2. Efficient 3D tokenization with superpoints instead of dense voxel backbones.
3. Auto-vocabulary and text-point alignment inspired by 3D-AVS.

The current codebase includes the main UAVScenes pipeline, a complete
VLM/Caption2Tag AutoVoc front end, SegEarth/SAM3-style evidence caching,
superpoint/QFE lifting modules, H3D/Hessigheim supplementary experiments, RGB
point-cloud rendering ablations, and analysis scripts used to validate the
method on real data.

## Repository layout

`aerial_avs/`

- `aerial_avs/`
  Core Python package for AutoVoc proposal, evidence cache, superpoints,
  projection/lifting, segmentation, metrics, geometry descriptors, gated fusion,
  and losses.
- `scripts/`
  End-to-end experiment, analysis, download, and validation scripts.

## Core package

The package contains reusable modules that can be imported into larger training
or evaluation codebases:

- `aerial_avs.geometry`
  Superpoint geometry descriptors and edge-level geometric features.
- `aerial_avs.projection`
  3D-to-2D projection and feature sampling helpers.
- `aerial_avs.attention`
  Geometry-aware cross-modal attention utilities.
- `aerial_avs.losses`
  TPSS-style alignment loss and topology regularization.
- `aerial_avs.uavscenes`
  UAVScenes data utilities.
- `aerial_avs.autovoc`
  VLM/caption JSON parsing, Caption2Tag, remote-sensing synonym normalization,
  vocabulary scoring, and verification.
- `aerial_avs.evidence`
  SegEarth/SAM3 logits and presence-score cache schema.
- `aerial_avs.superpoints`
  Voxel superpoint partition plus adapters for external GrowSP/SPT/EZ-SP
  partitions.
- `aerial_avs.lifting`
  SPFE/QFE footprint evidence lifting.
- `aerial_avs.segmentation`
  Verified-vocabulary label assignment and superpoint-to-point expansion.
- `aerial_avs.evaluation`
  Closed-set Hungarian metrics and open-vocabulary diagnostics.

## Main scripts

Main UAVScenes experiments:

- `scripts/run_full_aerial_avs_uavscenes.sh`
- `scripts/00_prepare_uavscenes_index.py`
- `scripts/01_generate_vlm_autovoc.py`
- `scripts/02_extract_segearth_evidence.py`
- `scripts/03_build_superpoints.py`
- `scripts/04_lift_evidence_qfe.py`
- `scripts/05_verify_autovoc.py`
- `scripts/06_run_aerial_avs_segmentation.py`
- `scripts/07_evaluate_open_vocab.py`
- `scripts/aerial_avs_sam3_uavscenes.py`
- `scripts/aerial_avs_qfe_autovoc_uavscenes.py`
- `scripts/aerial_avs_final_uavscenes.py`
- `scripts/compare_uavscenes_innovations.py`
- `scripts/benchmark_uavscenes_geo_fusion.py`

Supplementary experiments:

- `scripts/aerial_avs_h3d_pseudo_ortho.py`
- `scripts/aerial_avs_rgb_pcloud_uavscenes.py`
- `scripts/geo_growsp_uavscenes.py`

Validation and preparation:

- `scripts/prepare_uavscenes_server.py`
- `scripts/test_uavscenes_real_frame.py`
- `scripts/test_aerial_avs_pipeline.py`

Dataset and utility scripts:

- `scripts/download_uavscenes_keyframe.sh`
- `scripts/download_h3d_lidar_parallel.sh`
- `scripts/h3d_ftps_tool.py`

## Datasets

The code was developed around:

- `UAVScenes`
  Main multimodal benchmark with paired imagery, LiDAR, poses, and labels.
- `H3D / Hessigheim`
  Supplementary UAV LiDAR benchmark used here for pseudo-orthophoto and RGB
  point-cloud generalization experiments.

Dataset files, caches, weights, and experiment outputs are intentionally
excluded from version control by `.gitignore`.

## What has been validated

Current experiments in this repository already cover:

1. Real UAVScenes data loading and projection sanity checks.
2. Superpoint purity and geometric statistics on real frames.
3. QFE/SPFE-based evidence lifting for auto-vocabulary segmentation.
4. H3D pseudo-orthophoto experiments.
5. RGB point-cloud rendering as a no-paired-image fallback ablation.

## Typical usage

Smoke test:

```bash
python3 scripts/test_aerial_avs_pipeline.py
```

Real UAVScenes validation:

```bash
python3 scripts/test_uavscenes_real_frame.py
```

Auto-vocabulary UAVScenes experiment:

```bash
bash scripts/run_full_aerial_avs_uavscenes.sh
```

Validated QFE AutoVoc experiment using the existing fast path:

```bash
bash scripts/run_aerial_avs_qfe_autovoc_fullscene100.sh
```

Generate a 3D-AVS-style caption vocabulary file:

```bash
python3 scripts/01_generate_vlm_autovoc.py \
  --image-list cache/uavscenes_image_list_100.txt \
  --model /path/to/Qwen2.5-VL-7B-Instruct \
  --out cache/aerial_avs/uavscenes_vlm_autovoc_100.json
```

When the VLM weights are not available, the script falls back to a deterministic
image-prior captioner for smoke tests. Full paper experiments should use a real
VLM backend.

## Status

This repository is an actively consolidated research code release. It is meant
to provide the code used for our Aerial-AVS experiments and ablations, rather than
to serve as a packaged benchmark framework.

