"""Real checkpoint regression against the untouched upstream implementation."""
import importlib.util
import os
from pathlib import Path

import pytest
import torch


pytestmark = pytest.mark.skipif(os.environ.get('RUN_RA_MODEL_TESTS') != '1',
                                reason='Set RUN_RA_MODEL_TESTS=1 with the local released checkpoint')


def test_original_output_preserved_and_3d_branch_receives_gradient():
    from relsgg import RelateAnything
    from relsgg.checkpoint import load_state
    from relsgg.model import RelSGG
    assert hasattr(RelSGG, 'enable_geometry3d'), 'Optional 3D geometry injection is not implemented'

    upstream = Path(os.environ.get('RA_UPSTREAM', '/mnt/nfs_a/lingzhen/SSG/RelateAnything'))
    device = os.environ.get('RA_TEST_DEVICE', 'cpu')
    torch.manual_seed(12)
    api = RelateAnything.from_checkpoint(str(upstream / 'checkpoints/relsgg-vits16plus/model.pth'),
                                        predicates=['attached to', 'same part'], device=device, strict=True)
    model = api.model.eval()
    assert hasattr(model, 'enable_geometry3d'), 'Optional 3D geometry injection is not implemented'
    spec = importlib.util.spec_from_file_location('relsgg.model.upstream_reference', upstream / 'relsgg/model/relsgg.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    reference = original.RelSGG(model.config).to(device).eval()
    load_state(reference, model.state_dict(), strict=True)
    reference.vocab_head.is_reparameterized = False
    model.vocab_head.is_reparameterized = False
    inputs = dict(images=torch.zeros(1, 3, 96, 96, device=device),
                  boxes=torch.tensor([[[.25, .5, .2, .5], [.75, .5, .3, .6]]], device=device),
                  precomputed_features=torch.randn(1, 6, 6, model.backbone.d_model, device=device))
    with torch.no_grad():
        expected = reference(**inputs)
        model.enable_geometry3d(eta=0.0)
        actual = model(**inputs)
        b3 = torch.tensor([[[[0., 0., 0.], [1., 1., 1.]], [[2., 0., 0.], [3., 1., 1.]]]], device=device)
        zero = model(**inputs, boxes3d=b3, scene_scale=torch.tensor([4.], device=device))
    for key in ['logits', 'pair_logits', 'sub_idx', 'obj_idx', 'valid_mask']:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        torch.testing.assert_close(zero[key], expected[key], rtol=0, atol=0)
    with pytest.raises(RuntimeError):
        model.enable_geometry3d()
    with torch.no_grad():
        model.geometry3d_adapter.eta.fill_(.01)
    out = model(**inputs, boxes3d=b3, scene_scale=torch.tensor([4.], device=device))
    out['logits'][out['valid_mask']].square().mean().backward()
    assert model.geometry3d_adapter.encoder[0].weight.grad.abs().sum() > 0
    assert model.geometry3d_adapter.eta.grad.abs() > 0

    # Exercise the real training interfaces too: text templates, object counts,
    # category alignment and the original seven losses must work together.
    from adapt3d.run import forward_view, install_training
    install_training(model, [dict(predicates=['attached to', 'same part'],
                                  classes=['chair', 'table'],
                                  relationships=[[10, 20, 'attached to']])], api.text_student, device)
    view = dict(image=inputs['images'], boxes=inputs['boxes'],
                features=inputs['precomputed_features'], boxes3d=b3,
                scene_scale=torch.tensor([4.], device=device),
                targets=[dict(relations=torch.tensor([[0, 1, 0]]),
                              entity_labels=torch.tensor([0, 1]))])
    model.train()
    model.backbone.eval()
    model.zero_grad(set_to_none=True)
    trained = forward_view(model, view, device, geometry=True, training=True)
    assert torch.isfinite(trained['loss'])
    trained['loss'].backward()
    assert model.geometry3d_adapter.encoder[0].weight.grad.abs().sum() > 0
    assert model.vocab_head.gate_mlp[2].weight.grad.abs().sum() > 0
