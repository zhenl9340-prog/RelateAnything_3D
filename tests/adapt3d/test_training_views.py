import pytest
import torch


def test_training_view_selection_records_background_exclusions():
    from adapt3d.run import select_training_views
    positive = dict(scene_id='scene', view_id=3,
                    targets=[dict(relations=torch.tensor([[0, 1, 2]]))])
    background = dict(scene_id='scene', view_id=8,
                      targets=[dict(relations=torch.empty(0, 3, dtype=torch.long))])
    selected, excluded = select_training_views([[background, positive]])
    assert selected == [positive]
    assert excluded == [dict(scene_id='scene', view_id=8, reason='no positive relation')]
    with pytest.raises(ValueError, match='positive'):
        select_training_views([[background]])
