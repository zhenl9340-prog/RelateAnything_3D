# Minimal RelateAnything 3D Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Complete a minimal optional 3D geometry adaptation using existing RGB2SSG 20/8 inputs.

**Architecture:** Preserve upstream RA and install one optional geometry residual. Keep data preparation and global-pair aggregation outside the network. Reuse existing checkpoints and selected frames.

**Tech Stack:** Python, PyTorch, NumPy, existing RGB2SSG HDF5 export environment, pytest.

**Spec:** `docs/adapt3d/design.md`

## Global Constraints

- Fixed upstream commit: 197ac47d645f106e8beb79e49a3f62b91fcbe91f.
- Native IGGT coordinates and scale; no gravity or orientation correction.
- Reuse comparison20 final labels, matching and frames; no 160/26 migration.
- No extra GNN, point encoder, learned aggregation or replacement relation head.
- Keep original per-image RA losses and candidate selection for the first version.

## Review Focus

- Nonconsecutive instance IDs and differently ordered per-view boxes must resolve to the correct global edge.
- Missing or zero-visible views must not become negative predictions or NaN loss.
- none and same part must preserve the inherited dataset meaning.
- Cached DINO features must not disable gradients in the relation/3D branch.
- No-3D mode must preserve upstream loading and prediction behavior.

## Task 1: Data, geometry and aggregation contracts

**Files:** `adapt3d/data.py`, `adapt3d/prepare.py`, `adapt3d/fusion.py`, `relsgg/model/geometry3d.py`, `tests/adapt3d/test_contracts.py`.

**Interfaces:** Scene manifests hold source_prediction, frame IDs, nodes with pred_id/gt_id/class/AABB, and source relationships. `load_views(manifest, image_size)` returns images, normalized boxes, global IDs, box3d, scene_scale and RA targets. `aggregate_records(records)` returns directed pair IDs, mean logits and evidence. `pair_geometry3d(subject, object, scale)` returns 17 dimensions.

- [x] Write and run failing tests for sparse IDs, box scaling, background/same-part targets, directed fusion, missing records and differentiability.
- [x] Implement the adapter and geometry helpers, then run the contract tests.
- [x] Export a train and validation manifest from the existing comparison20 HDF5; record source hashes and frame IDs.

## Task 2: Optional geometry injection

**Files:** `relsgg/model/relsgg.py`, `tests/adapt3d/test_model.py`.

**Interfaces:** `model.enable_geometry3d(eta=0.01)` installs the branch. Forward accepts optional boxes3d and scene_scale, preserving the original signature defaults and outputs.

- [x] Write a failing test for optional injection and nonzero branch gradients.
- [x] Add only the explicit install method and geometry addition at the existing geometry feature site.
- [x] Run regression comparison against the unchanged upstream model with released weights and identical fixed synthetic features; separately exercise real RGB features in training.

## Task 3: Real execution and review

**Files:** `adapt3d/run.py`, `adapt3d/evaluate.py`, `README_3D.md`, run outputs.

- [x] Load original weights strictly before enabling the branch; construct vocabulary-specific supervision using existing RA interfaces.
- [x] Cache frozen backbone features, run original/3D inference and inspect coverage.
- [x] Run finite original-loss training, verify gradients and save/reload consistency; log all changed settings.
- [x] Run upstream tests and adaptation tests; request a fresh final code review.
- [x] Write a changes map, commands, metrics and limitations. Mark only verified checks complete.
