import torch


def test_candidate_export_keeps_low_scores_for_interactive_thresholds():
    from adapt3d.evaluate import evaluate_predictions
    scene = dict(scene_id='s', predicates=['supported by', 'same part'],
                 nodes=[dict(pred_id=7, gt_id=1), dict(pred_id=42, gt_id=2)],
                 relationships=[[7, 42, 'supported by']], gt_relationships=[])
    fused = dict(pair_ids=torch.tensor([[7, 42], [42, 7]]), evidence_view_ids=[[4], [5]])
    _, graph = evaluate_predictions(scene, fused, torch.tensor([[.4, .1], [.2, .3]]))
    assert graph['edges'] == []
    assert len(graph['candidate_edges']) == 2
    assert graph['candidate_edges'][0]['evidence_view_ids'] == [4]
    assert graph['candidate_edges'][0]['predicate'] == 'supported by'


def test_common_fingerprint_ignores_only_added_branch():
    from adapt3d.run import common_state_fingerprint
    model = torch.nn.Linear(2, 2)
    first = common_state_fingerprint(model)
    model.geometry3d_adapter = torch.nn.Linear(2, 2)
    assert common_state_fingerprint(model) == first
    with torch.no_grad():
        model.bias.add_(1)
    assert common_state_fingerprint(model) != first
