# Execution ledger

- 2026-10-29: User authorized autonomous planning/testing with minimal changes, existing 20/8 protocol and native IGGT coordinates. No additional design approval requested for these already authorized steps.
- Source audit: RA is at the document's exact commit. RGB2SSG comparison20 supersedes the older l20_support single-scene cache for final labels and splits.
- Ruling: Keep original per-view RA losses for this first implementation; defer scene-level BCE/NCE. This reduces changed variables but leaves the training/fusion objective mismatch for a later controlled experiment.
- Ruling: Treat eight nonempty predicates as the RA vocabulary and none as absence, preserving its original background mechanism. Decoder scores are not MonoSSG's nine-way CE probabilities; document this explicitly.
- Ruling: Export existing HDF5 using RGB2SSG's environment because the existing RA runtime has no h5py. Do not install into or change the existing RA environment.
- Runtime fixes: use the upstream text encoder's named `{p}` template and pass explicit per-image box counts. Both failures were reproduced before correction. Extended released-checkpoint regression to cover actual training and gate gradients.
- Review: all-background views can produce an empty upstream sigmoid mean. Preserve the original loss code by excluding these views from training with provenance; keep them during inference. Mixed/empty selection tests added; neither smoke scene loses a training view.
- Review: rename supplementary mapped-GT metric to `unique_GT_semantic_any_fragment_recall`, because separate fragments can contribute different predicate guesses. Final independent rereview found no outstanding Critical or Important issue.
- Verification: final full suite 139 passed, 4 skipped; actual released-checkpoint integration separately 1 passed. Original-disabled and eta-zero outputs exactly match untouched upstream. See outputs/adapt3d/tests-full-final.log and tests-training-integration.log.
- Real run: smoke-20261029-03 completed all 160 steps, finite loss 3.9611 to 1.2613, nonzero geometry/text-gate gradients, strict checkpoint reload and fused-output comparison passed. Script measured 66.02 seconds, peak PyTorch allocated memory 823.83 MiB.
- Interpretation: train source-positive recall 15.15% to 100%, validation 50% to 30%; source candidate positive coverage 100% on both. Narrow one-scene overfitting, not evidence of 3D benefit. Complete-GT semantic any-fragment recall is only 5% train / 7.69% validation. No full-dataset or matched 2D-finetune comparison was run.
