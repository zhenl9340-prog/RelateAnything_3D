# Upright matched A/B/C comparison

User-approved scope: 3RScan clockwise 90 degrees; MetaCam unchanged; identical frames, predicted instances, vocabulary and evaluation truth across A/B/C; explicitly show box/annotation provenance and recall numerators/denominators; separate same part; minimal changes.

## Decisions

- Keep original one train / one validation public scene, seed2021, 160 updates, optimizer/loss/backbone settings. Retrain B and C from released weights on the upright public train scene. Do not train on MetaCam or choose checkpoints from validation.
- Retain 8 supplied predicate strings (including same part) in all models/training. Report semantic positives excluding same part as the main metric, same part separately, and combined count for compatibility. Removing a candidate or relabelling training would confound the requested input correction.
- Use the same public inherited GT-filtered instance sets and same external all-valid-IGGT instance sets as the preceding diagnostic. They differ between datasets but are identical across A/B/C within every scene.
- Every model receives the same image tensor, 2D boxes and IDs; C additionally receives existing native 3D boxes. No 3D axis alignment. Data loader reads an explicit per-scene RGB rotation field.
- Unknown MetaCam pairs never become negatives. Human-confirmed subset separate from mixed/assistant-draft annotations. Source provenance prominent in viewer.
- Reuse the existing viewer and fusion; extend export for MetaCam and upright assets. Preserve previous results as historical files. Serve the new run under the existing loopback website.

## Tasks / checks

1. Add tests for manifest-driven rotation preserving targets/native boxes and separated counted metrics. Implement small loader/evaluation helpers.
2. Write fixed manifests; run B/C sequentially with matched initial state/sample order, strict checkpoint reload. Run A/B/C on the same six scenes and save input fingerprints and evaluation counts.
3. Extend viewer/export, including unknown status and scoped precision, source paths, frame orientation, semantic/same-part/combined counts. Check real browser image/box alignment, scene selection, evidence, thresholds and mobile layout.
4. Check official original 3DSSG vs segment-protocol same part, official RA default/deployment/training vocab evidence. Record limits of conclusions. Fresh read-only final review required by executing-plans.

## Ledger

- Reuse existing adaptation checkout. User already specified design and authorized autonomous testing; no redundant design approval. Existing minimal model patch remains unchanged.
- Completed B/C retraining (160 steps each), strict reload and six-scene A/B/C inference. All initial-weight/order/input/evaluation checks passed.
- Completed split metrics, source/annotation-status disclosure, explicit unknown handling, upright export, browser inspection and six-scene interaction checks.
- Fresh reviewer identified a legacy-export schema/CSS regression; reproduced with a failing test and repaired. Final remote suite: 151 passed, 4 skipped. JS core: 4 passed.
- Official same-part provenance and open-vocabulary caveat recorded in upright-comparison-results.md. No further model changes made.
