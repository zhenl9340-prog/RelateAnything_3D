"""Full denominators and GT deduplication must survive missing candidate pairs."""
import importlib
import pytest
import torch


def test_uncovered_positives_count_and_fragments_do_not_duplicate_gt_hits():
    try:
        evaluate = importlib.import_module('adapt3d.evaluate').evaluate_predictions
    except ModuleNotFoundError as error:
        pytest.fail(f'Evaluation not implemented: {error}')
    scene = dict(scene_id='s', predicates=['supported by', 'attached to', 'same part'],
                 nodes=[dict(pred_id=7, gt_id=1), dict(pred_id=42, gt_id=2), dict(pred_id=99, gt_id=1)],
                 relationships=[[7, 42, 'supported by'], [99, 42, 'supported by'],
                                [42, 7, 'attached to'], [7, 99, 'same part']],
                 gt_relationships=[[1, 2, 'supported by'], [2, 1, 'attached to']])
    fused = dict(pair_ids=torch.tensor([[7, 42], [99, 42], [7, 99]]), evidence_view_ids=[[11], [12], [11, 12]])
    scores = torch.tensor([[.9, .1, .1], [.9, .1, .1], [.1, .1, .9]])
    metrics, graph = evaluate(scene, fused, scores)
    assert metrics['candidate_positive_recall'] == .75
    assert metrics['positive_R_at_1'] == .75
    assert metrics['unique_GT_semantic_any_fragment_recall'] == .5
    assert metrics['thresholded_precision'] == 1.
    assert graph['edges'][0]['subject_id'] == 7
    empty = dict(pair_ids=torch.empty(0, 2, dtype=torch.long), evidence_view_ids=[])
    metrics, _ = evaluate(scene, empty, torch.empty(0, 3))
    assert metrics['positive_R_at_1'] == 0.
    assert metrics['unique_GT_semantic_any_fragment_recall'] == 0.
