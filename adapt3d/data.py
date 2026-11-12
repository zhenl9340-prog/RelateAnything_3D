"""Read existing RGB2SSG predictions; GT labels never change images or geometry."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch


def load_views(manifest, image_size=448):
    from relsgg import RelateAnything
    scene = json.loads(Path(manifest).read_text()) if not isinstance(manifest, dict) else manifest
    source = Path(scene['source_prediction'])
    images = np.load(source / 'images.npy', mmap_mode='r')
    masks = None if 'view_boxes' in scene else np.load(source / 'instance_masks.npy', mmap_mode='r')
    if len(images) != len(scene['frame_ids']):
        raise ValueError('Frame IDs and cached images disagree')
    nodes = sorted(scene['nodes'], key=lambda n: n['pred_id'])
    ids = [n['pred_id'] for n in nodes]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate global instance ID')
    if len(nodes) < 2:
        return []
    boxes3d = torch.tensor([n['bbox3d'] for n in nodes], dtype=torch.float32)
    scene_scale = (boxes3d[:, 1].amax(0) - boxes3d[:, 0].amin(0)).norm().clamp(min=1e-6)
    labels = {name: i for i, name in enumerate(scene['classes'])}
    predicates = {name: i for i, name in enumerate(scene['predicates'])}
    views = []
    for frame, image in enumerate(images):
        _, height, width = image.shape
        boxes, visible = [], []
        inherited = {int(row['pred_id']): row['box'] for row in scene.get('view_boxes', {}).get(str(frame), [])}
        for i, oid in enumerate(ids):
            if masks is None:
                if oid not in inherited:
                    continue
                x1, y1, x2, y2 = inherited[oid]
            else:
                yy, xx = np.nonzero(masks[frame] == oid)
                if len(xx) < 20 or xx.max() - xx.min() < 1 or yy.max() - yy.min() < 1:
                    continue
                x1, y1, x2, y2 = xx.min(), yy.min(), xx.max() + 1, yy.max() + 1
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError('Inherited ROI lies outside its cached image grid')
            boxes.append([(x1+x2)/(2*width), (y1+y2)/(2*height), (x2-x1)/width, (y2-y1)/height])
            visible.append(i)
        if len(visible) < 2:
            continue
        global_ids = [ids[i] for i in visible]
        local = {oid: i for i, oid in enumerate(global_ids)}
        relations = []
        for sub, obj, predicate in scene['relationships']:
            if sub in local and obj in local and predicate != 'none':
                if predicate not in predicates:
                    raise ValueError(f'Unknown predicate: {predicate}')
                relations.append([local[sub], local[obj], predicates[predicate]])
        rgb = np.rint(np.clip(image.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
        tensor, _, _ = RelateAnything._to_chw(Image.fromarray(rgb), image_size)
        views.append(dict(scene_id=scene['scene_id'], view_id=scene['frame_ids'][frame], frame_index=frame,
                          image=tensor, boxes=torch.tensor(boxes, dtype=torch.float32).unsqueeze(0),
                          global_ids=torch.tensor(global_ids), boxes3d=boxes3d[visible].unsqueeze(0),
                          scene_scale=scene_scale.reshape(1),
                          targets=[dict(relations=torch.tensor(relations, dtype=torch.long).reshape(-1, 3),
                                        entity_labels=torch.tensor([labels[nodes[i]['label']] for i in visible]))]))
    degrees = scene.get('rgb_clockwise_degrees', 0)
    if degrees:
        from .orientation import rotate_view
        views = [rotate_view(view, degrees) for view in views]
    return views
