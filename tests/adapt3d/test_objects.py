import torch
import pytest


def test_object_logits_reuse_two_existing_projections_without_gt():
    from adapt3d.objects import object_logits
    from types import SimpleNamespace
    model=SimpleNamespace(sub_text_proj=torch.nn.Identity(),obj_text_proj=torch.nn.Identity(),config=SimpleNamespace(infonce_temp=.5))
    result=object_logits(model,torch.tensor([[3.,0.],[0.,4.]]),torch.eye(2))
    torch.testing.assert_close(result,torch.tensor([[2.,0.],[0.,2.]]))


@pytest.mark.skipif(not torch.cuda.is_available(),reason='GPU integration')
def test_object_logits_accept_cpu_text_encoder_output_with_gpu_features():
    from adapt3d.objects import object_logits
    from types import SimpleNamespace
    model=SimpleNamespace(sub_text_proj=torch.nn.Identity(),obj_text_proj=torch.nn.Identity(),config=SimpleNamespace(infonce_temp=.5))
    result=object_logits(model,torch.tensor([[3.,0.]],device='cuda'),torch.eye(2))
    torch.testing.assert_close(result.cpu(),torch.tensor([[2.,0.]]))


def test_multiview_objects_align_by_id_and_do_not_fill_unseen_nodes():
    from adapt3d.objects import fuse_objects
    records=[dict(view_id=7,ids=[9,3],logits=torch.tensor([[4.,0.],[0.,2.]])),
             dict(view_id=8,ids=[3],logits=torch.tensor([[6.,0.]]))]
    result=fuse_objects(records,['chair','table'])
    assert result[9]['pred_label']=='chair'
    assert result[3]['pred_label']=='chair' and result[3]['logits']==[3.,1.]
    assert result[3]['evidence_view_ids']==[7,8] and 42 not in result
    with pytest.raises(ValueError,match='Duplicate'):
        fuse_objects([dict(view_id=1,ids=[3,3],logits=torch.zeros(2,2))],['chair','table'])


def test_triplet_requires_both_classes_and_relation_and_excludes_unknown_gt():
    from adapt3d.objects import evaluate_objects
    scene=dict(nodes=[dict(pred_id=i,label=label) for i,label in [(1,'chair'),(2,'table'),(3,'unlabelled'),(4,'tv'),(5,'chair')]],
               relationships=[[1,2,'standing on'],[2,1,'same part'],[3,1,'attached to'],[4,1,'standing on'],[5,1,'standing on']])
    nodes={1:dict(pred_label='chair'),2:dict(pred_label='chair'),3:dict(pred_label='table'),4:dict(pred_label='chair')}
    edges=[dict(subject_id=s,object_id=o,predicate=p) for s,o,p in scene['relationships']]
    r=evaluate_objects(scene,nodes,edges,['chair','table'])
    assert r['objects']['hit']==1 and r['objects']['total']==4
    assert r['objects']['unknown_gt']==1 and r['objects']['oov_gt']==1
    assert r['objects']['covered']==3 and r['objects']['in_vocabulary']['total']==3
    assert r['triplet_semantic']['total']==3 and r['triplet_semantic']['hit']==0
    assert r['triplet_semantic']['excluded_unknown_gt']==1
    nodes[2]['pred_label']='table'
    r=evaluate_objects(scene,nodes,edges,['chair','table'])
    assert r['triplet_semantic']['hit']==1 and r['triplet_same_part']['hit']==1


def test_metacam_display_label_is_reference_not_prediction_placeholder():
    from adapt3d.objects import evaluate_objects
    scene=dict(nodes=[dict(pred_id=1,label='prediction',display_label='chair')],relationships=[])
    r=evaluate_objects(scene,{1:dict(pred_label='chair')},[],['chair'])
    assert r['objects']['hit']==r['objects']['total']==1


@pytest.mark.skipif(not torch.cuda.is_available(),reason='GPU checkpoint integration')
def test_resized_checkpoint_cpu_vocabulary_is_checked_by_value_not_device():
    from relsgg.checkpoint import load_state
    from adapt3d.objects import verify_object_vocabulary
    model=torch.nn.Module();model.register_buffer('W_obj',torch.zeros(2884,2,device='cuda'))
    load_state(model,{'W_obj':torch.eye(2)},strict=True)
    assert model.W_obj.device.type=='cpu'
    verify_object_vocabulary(model,torch.eye(2,device='cuda'))
    with pytest.raises(AssertionError):
        verify_object_vocabulary(model,torch.ones(2,2,device='cuda'))
