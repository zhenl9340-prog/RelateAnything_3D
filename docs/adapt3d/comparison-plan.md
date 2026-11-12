# Three-version comparison and local viewer implementation plan

> **For agentic workers:** Use superpowers:executing-plans task-by-task. Continue within the user's existing authorization to plan and test autonomously.

**Goal:** Compare A (published weights), B (2D finetune), C (3D finetune) under matched conditions and serve a usable interactive viewer through a local SSH forward.

**Architecture:** Keep the model unchanged. Add training provenance and complete candidate exports to the existing runner, generate a static data bundle with sampled native IGGT points and RGB frames, and serve only that bundle on remote loopback. Use a buildless HTML/JS viewer with no remote CDN dependencies.

**Tech Stack:** Existing PyTorch/Python environment, NumPy/Pillow, HTML/CSS/Canvas/JavaScript, Python HTTP server, OpenSSH.

**Spec / scope:** User requests continuing the A/B/C comparison and a web page forwarded locally. Preserve native coordinates, existing 20/8 data, minimal changes, and the earlier 1 train + 1 validation scene / 160-step diagnostic. Same seed, train-view order, base weights, candidate budgets, losses and optimizer settings; reset training RNG after adapter initialization. The earlier C run is historical, not the new matched comparison. No full-dataset benefit claim.

## Review focus

- A means weights without finetuning; B/C differ by the geometry branch. Names must not imply different base models.
- Below-threshold candidates must remain available to the viewer; missing candidates are uncovered, not background predictions.
- Scores are uncalibrated; fixed recall metrics must not silently change with the UI display threshold.
- RGB masks, sparse instance IDs, 3D boxes and relationship evidence must match native source data.
- Serve only generated assets on remote localhost; bind local forwarding to localhost and preserve existing jobs/ports.

## Task 1: Matched comparison

- [x] Add failing tests for full candidate export and common-weight fingerprint.
- [x] Implement diagnostic-only changes in `adapt3d/run.py` / `evaluate.py`; record common initial state fingerprint and training RNG reset.
- [x] Run tests, then B and C sequentially on a free GPU for 160 steps. Check both reloads and identical A output, common initialization and sampled frame order.

## Task 2: Data bundle and viewer

- [x] Add tests for verification of comparison provenance, sparse-ID asset sampling, and threshold / missing-pair display logic.
- [x] Implement `adapt3d/viewer_export.py`, `viewer/index.html`, `viewer/app.js`, `viewer/style.css` and small pure JS comparison helpers.
- [x] Include clear A/B/C cards, scene/frame selection, RGB boxes, orbitable IGGT point cloud, selectable relation layers, GT/prediction table, pair highlighting, threshold and error filters, and real loss curves.
- [x] Export the two real scenes, inspect generated image/point/ID consistency and verify browser interactions.

## Task 3: Local access and handoff

- [x] Run a server bound to remote 127.0.0.1 and a hidden local SSH forward, choosing unoccupied ports. Record owned PIDs and reproducible start/stop instructions.
- [x] Verify HTTP and browser behavior through the actual local URL, then open it for the user.
- [x] Run appropriate regression checks and a fresh read-only final review; document results and limitations.

## Execution ledger

- Ruling: continue in the existing isolated adapt3d-minimal checkout; no new model or package stack. User already delegated routine planning/testing and requested local forwarding.
- Ruling: use the same two scenes and 160 steps to complete the comparison just explained, so this is a diagnostic, not a larger training study. This limits conclusions about generalization.
- Ruling: use native 3D points and shared instance geometry for all three relation layers; differences in the page are model relation predictions, not separate reconstructions.
- Task 1 complete: comparison-20261029-01 B/C finished 160 steps on GPU7; both strict reloads passed. Export verifies same common initial fingerprint, data/settings/frame order and A predictions. Train recall both 100%, validation both 30%.
- Task 2 complete: exported two scenes with native sampled point cloud, masks, RGB and all candidates. Python full suite 143 passed / 4 skipped; JS 3 passed. Desktop/mobile screenshots inspected; camera display enlarged after visual QA.
- Final review: one P2 missing candidate mislabeled as background, reproduced by new assertion then fixed; JS suite green. No deferred findings. No change to model architecture.
- Task 3 complete: remote HTTP PID3926836 and hidden local SSH PID26660 bind loopback18787. Actual HTTP and 15 browser checks passed with no browser errors. Keep both services running because the user requested a usable forwarded page.
- Git status: changes remain in the authorized isolated working tree; no commit/push or cleanup of user outputs. Local Git author identity is unset; no identity was fabricated.
