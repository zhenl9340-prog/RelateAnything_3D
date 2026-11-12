# A orientation and visibility diagnostic

User scope: test whether sideways RGB and restricted views explain weak A results; reuse the supplied real-robot reconstructions and annotations, with minimal changes. Existing autonomous testing authorization applies.

- Keep published A checkpoint, eight predicates, scoring, candidate budgets, source frames and instances fixed. Run 0 / clockwise 90 / counterclockwise 90 on the existing two 3RScan scenes and four saved MetaCam scenes. Rotate model-input RGB and normalized 2D boxes together; keep IDs, native 3D data and GT relation semantics fixed. Do not train or change the upstream model.
- Quantify selected-instance, co-view and candidate coverage separately from relationship classification. Deduplicate mapped full-GT facts; report their attainable ceiling. Edge-touching boxes are only a truncation proxy, not proof of occlusion.
- Reuse MetaCam_Showcase_20261026 saved preprocessing and inverse Sim3 to restore native coordinates. Use geometric/ROI-valid predicted nodes for inputs, regardless of annotations; evaluate only explicitly labelled pairs. Unknown pairs are ignored, never negatives. Report user-approved subset separately because dataset_v1 also includes assistant visual review.
- Add a diagnostic page to the existing loopback forwarded viewer; retain original A/B/C results and expose per-angle RGB/boxes, scores, coverage and label provenance.

## Execution

1. Test pixel/box rotation, visibility ceilings and reviewed-pair masking; implement isolated diagnostic utilities and saved-source importer.
2. Run all six scenes, verify angle-0 reproduces earlier A, assert candidate IDs are invariant where budgets permit, inspect upright direction from RGB (not best GT metric).
3. Export page and report, verify browser through local forwarding, and perform one fresh final read-only review per executing-plans.

## Rulings

- MetaCam dataset_v1 is mixed-provenance: inherited_user_accepted plus assistant_visual_review. Its four-scene result is external diagnostic evidence, not a fully human-labelled benchmark or new training data.
- Retain existing 3RScan inherited GT-filtered input scope for exact reproducibility; real scenes use all geometrically valid instances and label subsets only for scoring. Do not compare absolute scores as matched dataset experiments.
- No new model, rotation augmentation, gravity alignment, frame selection, checkpoint selection, or vocabulary expansion.

## Execution ledger

- Tasks 1–2 complete. Rotation/visibility/review-mask tests passed; actual baseline predictions exactly reproduced. Fixed accidental inclusion of smoke/provenance.json using original run manifest paths (new failing regression then green); resumed completed scenes and finished all six.
- Task 3 complete: diagnostic exported to existing loopback website under /orientation/. Original page 15 checks passed; new page scene/pair/frame/mobile/error checks passed and screenshots inspected. Results and limitations are in orientation-results.md. Fresh read-only review found no blocking issues; independently recomputed six-scene metrics and checked candidate/evidence correspondence. Final local HTTP returned 200.
