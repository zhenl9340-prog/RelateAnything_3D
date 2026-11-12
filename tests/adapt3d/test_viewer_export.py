import copy
import numpy as np
import pytest
import json
import sys


def test_original_export_entrypoint_emits_current_viewer_schema(tmp_path,monkeypatch):
    from adapt3d import viewer_export as export
    comparison=tmp_path/'run';output=tmp_path/'web'
    scene=dict(scene_id='s',nodes=[dict(pred_id=i,gt_id=i) for i in [1,2]],relationships=[[1,2,'standing on']],gt_relationships=[])
    manifest=tmp_path/'scene.json';manifest.write_text(json.dumps(scene))
    graph=dict(candidate_edges=[dict(subject_id=1,object_id=2,predicate='standing on',score=.9,predicate_scores={'standing on':.9},evidence_view_ids=[7])])
    for name in ['B-2d','C-3d']:
        directory=comparison/name;directory.mkdir(parents=True)
        for tag in ['original','final']:
            (directory/f'{tag}-s-graph.json').write_text(json.dumps(graph))
            (directory/f'{tag}-metrics.json').write_text(json.dumps({'s':{}}))
    monkeypatch.setattr(export,'read_run',lambda path:dict(path=path,provenance={'arguments':dict(train=[str(manifest)],validation=[],lr=1e-5,geometry_lr=1e-4)},loss=[]))
    monkeypatch.setattr(export,'validate_runs',lambda b,c:dict(steps=160,seed=2021))
    monkeypatch.setattr(export,'export_scene',lambda m,d:dict(id='s',split='train',nodes=scene['nodes'],frames=[],relationships=scene['relationships']))
    monkeypatch.setattr(sys,'argv',['export','--comparison',str(comparison),'--output',str(output)])
    export.main()
    data=json.loads((output/'data/s.json').read_text())
    assert data['models']['A']['counts']['semantic']['hit']==1
    assert (output/'provenance.css').exists()
    assert (output/'objects-core.mjs').exists() and (output/'objects-ui.mjs').exists()


def test_upright_preview_rotates_mask_and_absolute_roi_together():
    from adapt3d.viewer_export import upright_frame
    mask=np.zeros((6,10),dtype=int);mask[1:3,6:9]=7
    rgb=np.repeat((mask>0)[:,:,None],3,axis=2).astype(np.uint8)*255
    image,rotated,boxes=upright_frame(rgb,mask,[dict(pred_id=7,box=[6,1,9,3])],90)
    yy,xx=np.where(rotated==7)
    assert image.shape==(10,6,3)
    assert boxes==[dict(pred_id=7,box=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)])]
    assert np.array_equal(image[:,:,0]>0,rotated==7)


def test_comparison_rejects_mismatched_training_order_and_initial_weights():
    from adapt3d.viewer_export import validate_runs
    b = dict(provenance=dict(arguments=dict(mode='2d', train=['t'], validation=['v'], seed=2021,
                                          steps=2, lr=1e-5, eval_every=40, max_seconds=600),
                             common_initial_state_sha256='same', training_rng_seed=2021,
                             manifest_sha256={'t':'a', 'v':'b'}, candidate_budgets={'final':128}),
             result=dict(completed=True, reload_verified=True, steps=2),
             loss=[dict(scene_id='t',view_id=7), dict(scene_id='t',view_id=3)])
    c=copy.deepcopy(b); c['provenance']['arguments']['mode']='3d'
    assert validate_runs(b,c)['matched_training_order']
    c['loss'].reverse()
    with pytest.raises(ValueError,match='order'):
        validate_runs(b,c)
    c=copy.deepcopy(b); c['provenance']['arguments']['mode']='3d'
    c['provenance']['common_initial_state_sha256']='different'
    with pytest.raises(ValueError,match='initial'):
        validate_runs(b,c)


def test_point_sampling_preserves_native_coordinates_and_sparse_ids():
    from adapt3d.viewer_export import sample_points
    xyz=np.array([[1.,2.,3.],[4.,5.,6.],[np.nan,0,0],[7,8,9]])
    colors=np.array([[10,20,30],[40,50,60],[0,0,0],[70,80,90]],dtype=np.uint8)
    ids=np.array([7,42,7,-1])
    rows=sample_points(xyz,colors,ids,limit=20)
    assert rows == [[1.,2.,3.,10,20,30,7],[4.,5.,6.,40,50,60,42],[7.,8.,9.,70,80,90,-1]]
    assert sample_points(xyz,colors,ids,limit=1)==sample_points(xyz,colors,ids,limit=1)
