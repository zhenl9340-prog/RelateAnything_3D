import numpy as np
import torch
from adapt3d.data import load_views


def test_manifest_rotation_preserves_native_geometry_and_targets(tmp_path):
    images=np.zeros((1,3,6,10),dtype=np.float32)
    images[:,:,1:3,6:9]=1
    np.save(tmp_path/'images.npy',images)
    scene=dict(scene_id='s',source_prediction=str(tmp_path),frame_ids=[9],classes=['chair'],predicates=['same part','standing on'],
               nodes=[dict(pred_id=i,gt_id=i,label='chair',bbox3d=[[i,0,0],[i+1,1,1]]) for i in [3,9]],
               relationships=[[3,9,'standing on']],view_boxes={'0':[dict(pred_id=3,box=[6,1,9,3]),dict(pred_id=9,box=[0,3,4,6])]})
    base=load_views(scene,image_size=20)[0]
    rotated=load_views(dict(scene,rgb_clockwise_degrees=90),image_size=20)[0]
    torch.testing.assert_close(rotated['image'],torch.rot90(base['image'],-1,(-2,-1)))
    torch.testing.assert_close(rotated['boxes'][0,0],torch.tensor([1-2/6,.75,2/6,.3]))
    torch.testing.assert_close(rotated['boxes3d'],base['boxes3d'])
    torch.testing.assert_close(rotated['targets'][0]['relations'],base['targets'][0]['relations'])


def test_counted_metrics_separate_fragments_and_ignore_unknown_pairs():
    from adapt3d.counted_metrics import counted_metrics
    truth=[[1,2,'standing on'],[2,3,'same part'],[3,2,'same part'],[4,5,'none']]
    rows=[dict(subject_id=s,object_id=o,predicate=p,score=.9) for s,o,p in [(1,2,'standing on'),(2,3,'same part'),(4,5,'standing on'),(8,9,'standing on')]]
    result=counted_metrics(truth,rows)
    assert result['semantic']==dict(hit=1,total=1,covered=1,recall=1.0)
    assert result['same_part']==dict(hit=1,total=2,covered=1,recall=.5)
    assert result['combined']==dict(hit=2,total=3,covered=2,recall=2/3)
    assert result['thresholded']==dict(hit=2,predicted=3,positive=3,precision=2/3,recall=2/3)
    assert result['ignored_prediction_pairs']==1
