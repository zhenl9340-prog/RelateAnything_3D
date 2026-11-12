"""Catch swapped/global-ID corruption, false absent-view negatives and geometry errors."""
import importlib
import json

import numpy as np
import pytest
import torch


def module(name):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        pytest.fail(f"Required adaptation is not implemented: {error}")


def test_geometry_known_boxes_and_direction():
    fn = module('relsgg.model.geometry3d').pair_geometry3d
    s = torch.tensor([[[0., 0., 0.], [1., 1., 1.]]])
    o = torch.tensor([[[2., 0., 0.], [3., 1., 1.]]])
    got = fn(s, o, torch.tensor(2.))
    expected = torch.tensor([[1., 0., 0., 2., 0., 0., 0., 0., 0., 0., 1., .5, 0., 0., 0., 0., 0.]])
    torch.testing.assert_close(got, expected)
    reverse = fn(o, s, torch.tensor(2.))
    torch.testing.assert_close(reverse[:, :6], -got[:, :6])


def test_geometry_native_scale_translation_and_degenerate_boxes():
    fn = module('relsgg.model.geometry3d').pair_geometry3d
    s = torch.tensor([[[0., 0., 0.], [1., 2., 3.]]])
    o = s + .5
    torch.testing.assert_close(fn(s, o, torch.tensor(5.)), fn(s * 7 + 30, o * 7 + 30, torch.tensor(35.)))
    assert torch.isfinite(fn(torch.zeros_like(s), o, torch.tensor(5.))).all()
    with pytest.raises(ValueError):
        fn(s, o, torch.tensor(0.))


def test_geometry_residual_has_trainable_gradients():
    cls = module('relsgg.model.geometry3d').Geometry3DAdapter
    adapter = cls(d_model=8, eta=.01)
    x = torch.randn(4, 17)
    loss = (adapter(x) * torch.arange(8)).sum()
    loss.backward()
    assert adapter.eta.grad is not None and adapter.eta.grad.abs() > 0
    assert adapter.encoder[0].weight.grad.abs().sum() > 0


def record(view, pairs, values):
    return dict(scene_id='s', view_id=view, pair_ids=torch.tensor(pairs, dtype=torch.long).reshape(-1, 2),
                logits=torch.tensor(values, dtype=torch.float32).reshape(-1, 2).requires_grad_(),
                pair_logits=torch.zeros(len(pairs)))


def test_fusion_uses_global_directed_ids_and_ignores_missing_views():
    aggregate = module('adapt3d.fusion').aggregate_records
    a = record(1, [[42, 7], [7, 42]], [[2, 4], [9, 5]])
    b = record(2, [[42, 7]], [[6, 8]])
    out = aggregate([a, b, record(3, [], [])])
    assert out['pair_ids'].tolist() == [[7, 42], [42, 7]]
    torch.testing.assert_close(out['logits'], torch.tensor([[9., 5.], [4., 6.]]))
    assert out['evidence_view_ids'] == [[1], [1, 2]]
    out['logits'].sum().backward()
    torch.testing.assert_close(a['logits'].grad, torch.tensor([[.5, .5], [1., 1.]]))


def test_fusion_rejects_duplicate_view_pair_and_cross_scene_mix():
    aggregate = module('adapt3d.fusion').aggregate_records
    with pytest.raises(ValueError):
        aggregate([record(1, [[7, 42], [7, 42]], [[1, 2], [3, 4]])])
    a = record(1, [[7, 42]], [[1, 2]])
    b = record(2, [[7, 42]], [[1, 2]])
    b['scene_id'] = 'other'
    with pytest.raises(ValueError):
        aggregate([a, b])


def test_view_boxes_sparse_ids_and_none_is_not_a_positive(tmp_path):
    load = module('adapt3d.data').load_views
    images = np.zeros((2, 3, 16, 16), dtype=np.float32)
    masks = np.zeros((2, 16, 16), dtype=np.int32)
    masks[0, :8, :8] = 42
    masks[0, 8:, 8:] = 7
    masks[1, :, :] = 42  # One visible object cannot provide a pair.
    np.save(tmp_path / 'images.npy', images)
    np.save(tmp_path / 'instance_masks.npy', masks)
    scene = dict(scene_id='s', source_prediction=str(tmp_path), frame_ids=[11, 99],
                 classes=['chair', 'table'], predicates=['same part', 'standing on'],
                 nodes=[dict(pred_id=7, gt_id=2, label='table', bbox3d=[[0, 0, 0], [1, 1, 1]]),
                        dict(pred_id=42, gt_id=1, label='chair', bbox3d=[[2, 0, 0], [3, 1, 1]])],
                 relationships=[[42, 7, 'standing on'], [7, 42, 'none']])
    p = tmp_path / 'scene.json'
    p.write_text(json.dumps(scene))
    views = load(p, image_size=32)
    assert len(views) == 1 and views[0]['view_id'] == 11
    assert views[0]['global_ids'].tolist() == [7, 42]
    torch.testing.assert_close(views[0]['boxes'][0], torch.tensor([[.75, .75, .5, .5], [.25, .25, .5, .5]]))
    assert views[0]['targets'][0]['relations'].tolist() == [[1, 0, 1]]
    assert views[0]['image'].shape == (1, 3, 32, 32)
    scene['relationships'] = [[42, 7, 'same part']]
    p.write_text(json.dumps(scene))
    assert load(p, image_size=32)[0]['targets'][0]['relations'].tolist() == [[1, 0, 0]]
