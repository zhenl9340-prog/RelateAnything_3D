import torch
import json
from adapt3d.orientation import rotate_view, visibility_audit, reviewed_metrics


def test_public_manifest_selection_uses_original_run_not_directory_json_glob(tmp_path):
    from adapt3d.orientation import public_manifest_paths
    smoke = tmp_path / 'data' / 'adapt3d' / 'smoke'
    smoke.mkdir(parents=True)
    for name in ['scene_a.json', 'scene_b.json', 'provenance.json']:
        (smoke / name).write_text('{}')
    old = tmp_path / 'outputs/adapt3d/comparison-20261029-01/B-2d'
    old.mkdir(parents=True)
    (old/'provenance.json').write_text(json.dumps({'arguments':{'train':[str(smoke/'scene_b.json')], 'validation':[str(smoke/'scene_a.json')]}}))
    assert [p.name for p in public_manifest_paths(tmp_path)] == ['scene_a.json','scene_b.json']


def test_rotation_keeps_pixels_and_boxes_corresponding_and_drops_stale_features():
    image = torch.zeros(1, 3, 6, 10)
    image[:, :, 1:3, 6:9] = 1
    view = dict(image=image, boxes=torch.tensor([[[.75, 2/6, .3, 2/6]]]),
                global_ids=torch.tensor([9]), features=torch.ones(1))
    for degrees in [90, -90]:
        rotated = rotate_view(view, degrees)
        yy, xx = torch.where(rotated['image'][0, 0] > 0)
        h, w = rotated['image'].shape[-2:]
        expected = torch.tensor([(xx.min()+xx.max()+1)/(2*w), (yy.min()+yy.max()+1)/(2*h),
                                 (xx.max()-xx.min()+1)/w, (yy.max()-yy.min()+1)/h])
        torch.testing.assert_close(rotated['boxes'][0, 0], expected)
        restored = rotate_view(rotated, -degrees)
        torch.testing.assert_close(restored['image'], image)
        torch.testing.assert_close(restored['boxes'], view['boxes'])
        assert 'features' not in rotated
        assert rotated['global_ids'].tolist() == [9]
    assert 'features' in view


def test_visibility_deduplicates_fragments_and_counts_unrepresented_gt():
    scene = dict(nodes=[dict(pred_id=1, gt_id=10), dict(pred_id=2, gt_id=10), dict(pred_id=3, gt_id=20)],
                 relationships=[[1,3,'standing on'],[2,3,'standing on']],
                 gt_relationships=[[10,20,'standing on'],[30,20,'standing on']])
    views = [dict(global_ids=torch.tensor([1,3]), boxes=torch.tensor([[[.5,.5,.2,.2],[.1,.5,.2,.3]]]), view_id=7)]
    audit = visibility_audit(scene, views)
    assert audit['full_gt_semantic_facts'] == 2
    assert audit['full_gt_coview_reachable_facts'] == 1
    assert audit['full_gt_coview_ceiling'] == .5
    assert audit['positive_coview_coverage'] == .5
    assert audit['edge_touching_rois'] == 1


def test_unknown_pairs_are_not_false_positives_and_approved_subset_is_separate():
    annotation = dict(pairs=[dict(source=1,target=2,predicate='standing on',loss_mask=True,human_approved_for_training=True),
                            dict(source=2,target=1,predicate=None,loss_mask=False,human_approved_for_training=False),
                            dict(source=1,target=3,predicate='none',loss_mask=True,human_approved_for_training=False)])
    rows = [dict(subject_id=s,object_id=o,predicate='standing on',score=.9) for s,o in [(1,2),(2,1),(1,3),(3,4)]]
    metrics = reviewed_metrics(annotation, rows)
    assert metrics['reviewed']['positive_R_at_1'] == 1
    assert metrics['reviewed']['thresholded_precision'] == .5
    assert metrics['user_approved']['thresholded_precision'] == 1
    assert metrics['ignored_prediction_pairs'] == 2
