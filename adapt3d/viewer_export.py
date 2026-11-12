"""Export a static, offline A/B/C viewer from verified comparison runs."""
import argparse
import colorsys
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False,
                                    separators=(',', ':')), encoding='utf-8')


def read_run(path):
    path = Path(path)
    return dict(path=path, provenance=read_json(path/'provenance.json'),
                result=read_json(path/'result.json'),
                loss=[json.loads(x) for x in (path/'loss.jsonl').read_text().splitlines()])


def validate_runs(b, c):
    pb, pc = b['provenance'], c['provenance']
    ab, ac = pb['arguments'], pc['arguments']
    if (ab['mode'], ac['mode']) != ('2d', '3d'):
        raise ValueError('Expected B=2d and C=3d')
    for key in ['train', 'validation', 'seed', 'steps', 'lr', 'eval_every', 'max_seconds']:
        if ab[key] != ac[key]:
            raise ValueError(f'Mismatched comparison setting: {key}')
    for key in ['manifest_sha256', 'candidate_budgets', 'training_rng_seed']:
        if pb[key] != pc[key]:
            raise ValueError(f'Mismatched provenance: {key}')
    if not pb.get('common_initial_state_sha256') or pb['common_initial_state_sha256'] != pc.get('common_initial_state_sha256'):
        raise ValueError('Mismatched common initial model weights')
    for run in [b, c]:
        result = run['result']
        if not result['completed'] or not result['reload_verified'] or result['steps'] != ab['steps']:
            raise ValueError('Both runs must finish the requested steps and checkpoint reload')
        if len(run['loss']) != result['steps']:
            raise ValueError('Loss log length does not match completed steps')
    order = lambda run: [(x['scene_id'], x['view_id']) for x in run['loss']]
    if order(b) != order(c):
        raise ValueError('Mismatched training frame order')
    return dict(matched_initial_weights=True, matched_training_order=True,
                matched_data=True, both_reload_verified=True, steps=ab['steps'], seed=ab['seed'])


def sample_points(xyz, colors, ids, limit=14000):
    xyz, colors, ids = np.asarray(xyz), np.asarray(colors), np.asarray(ids)
    if xyz.shape != (len(ids), 3) or colors.shape != xyz.shape:
        raise ValueError('Point / RGB / instance arrays do not align')
    good = np.flatnonzero(np.isfinite(xyz).all(axis=1))
    if len(good) > limit:
        good = np.sort(np.random.default_rng(2021).choice(good, limit, replace=False))
    return [[*map(float, np.round(xyz[i], 6)), *map(int, colors[i]), int(ids[i])] for i in good]


def palette(oid):
    return [round(c*255) for c in colorsys.hsv_to_rgb((int(oid)*.61803398875) % 1, .62, .88)]


def same_original(a, b):
    rows = lambda graph: sorted(graph['candidate_edges'], key=lambda e: (e['subject_id'], e['object_id']))
    aa, bb = rows(a), rows(b)
    if len(aa) != len(bb):
        return False
    for x, y in zip(aa, bb):
        for k in ['subject_id', 'object_id', 'predicate', 'evidence_view_ids']:
            if x[k] != y[k]:
                return False
        if x['predicate_scores'].keys() != y['predicate_scores'].keys():
            return False
        if not np.allclose(list(x['predicate_scores'].values()), list(y['predicate_scores'].values()), rtol=1e-5, atol=1e-6):
            return False
    return True


def upright_frame(rgb,mask,boxes,degrees):
    if degrees not in [0,90,-90]:
        raise ValueError('Unsupported preview rotation')
    h,w=mask.shape
    transformed=[]
    for row in boxes:
        x1,y1,x2,y2=row['box']
        box=([h-y2,x1,h-y1,x2] if degrees==90 else [y1,w-x2,y2,w-x1] if degrees==-90 else [x1,y1,x2,y2])
        transformed.append(dict(pred_id=row['pred_id'],box=box))
    return np.rot90(rgb,-degrees//90).copy(),np.rot90(mask,-degrees//90).copy(),transformed


def export_scene(manifest, destination):
    scene = read_json(manifest)
    src = Path(scene['source_prediction'])
    folder = destination/scene['scene_id']
    folder.mkdir()
    images = np.load(src/'images.npy', mmap_mode='r')
    masks = np.load(src/'instance_masks.npy', mmap_mode='r')
    frames, nodes = [], scene['nodes']
    colors = {n['pred_id']: palette(n['pred_id']) for n in nodes}
    for n in nodes:
        n['color'] = colors[n['pred_id']]
        n['label'] = n.get('display_label',n['label'])
    for i, frame_id in enumerate(scene['frame_ids']):
        rgb = np.rint(np.clip(images[i].transpose(1, 2, 0), 0, 1)*255).astype(np.uint8)
        if 'view_boxes' in scene:
            boxes=scene['view_boxes'].get(str(i),[])
        else:
            boxes=[]
            for oid in colors:
                yy,xx=np.nonzero(masks[i]==oid)
                if len(xx)>=20 and np.ptp(xx)>=1 and np.ptp(yy)>=1:
                    boxes.append(dict(pred_id=oid,box=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)]))
        rgb,mask,boxes=upright_frame(rgb,masks[i],boxes,scene.get('rgb_clockwise_degrees',0))
        asset_id=frame_id if isinstance(frame_id,int) else i
        Image.fromarray(rgb).save(folder/f'frame-{asset_id}.jpg', quality=91)
        overlay = np.zeros((*mask.shape, 4), dtype=np.uint8)
        for oid, color in colors.items():
            overlay[mask == oid] = color + [100]
        Image.fromarray(overlay).save(folder/f'mask-{asset_id}.png')
        frames.append(dict(id=frame_id, width=rgb.shape[1], height=rgb.shape[0],
                           image=f"{scene['scene_id']}/frame-{asset_id}.jpg",
                           mask=f"{scene['scene_id']}/mask-{asset_id}.png", boxes=boxes))
    if 'source_package' in scene:
        package=Path(scene['source_package'])
        aligned=np.load(package/'reconstruction/points.npy',mmap_mode='r')
        inverse=np.asarray(read_json(package/'evaluation/alignment.json')['inverse_matrix_4x4'])
        xyz=(aligned@inverse[:3,:3].T+inverse[:3,3]).astype(np.float32)
        ids=np.load(package/'instances/instance_ids.npy',mmap_mode='r')
        flat=np.load(package/'reconstruction/source_pixel_indices.npy',mmap_mode='r')
    else:
        xyz = np.load(src/'valid_points.npy', mmap_mode='r')
        ids = np.load(src/'valid_instance_ids.npy', mmap_mode='r')
        flat = np.load(src/'valid_flat_indices.npy', mmap_mode='r')
    # Source flat indices index T,H,W. This preserves each sampled point's RGB.
    rgb = np.rint(np.clip(images.transpose(0, 2, 3, 1).reshape(-1, 3)[flat], 0, 1)*255).astype(np.uint8)
    cloud = sample_points(xyz, rgb, ids)
    write_json(folder/'cloud.json', cloud)
    return dict(id=scene['scene_id'], split=scene['split'], nodes=nodes, frames=frames,
                predicates=scene['predicates'], relationships=scene['relationships'],
                cloud=f"{scene['scene_id']}/cloud.json", point_count=len(cloud),
                source_point_count=len(xyz), gt_relationships=scene.get('gt_relationships',[]),
                input_provenance=scene.get('input_provenance',dict(boxes='既有 IGGT 实例 ROI / mask 外接框',
                    labels=str(manifest)+' 中继承的监督关系',selection=scene.get('input_scope','见原始清单'),
                    annotation_status='原始清单监督标注',orientation=f"清单记录旋转 {scene.get('rgb_clockwise_degrees',0)}°")),
                rgb_clockwise_degrees=scene.get('rgb_clockwise_degrees',0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    b, c = [read_run(args.comparison/name) for name in ['B-2d', 'C-3d']]
    checks = validate_runs(b, c)
    args.output.mkdir(parents=True, exist_ok=False)
    viewer = Path(__file__).resolve().parents[1]/'viewer'
    for name in ['index.html', 'style.css', 'provenance.css', 'app.js', 'core.mjs', 'objects-core.mjs', 'objects-ui.mjs']:
        shutil.copyfile(viewer/name, args.output/name)
    data = args.output/'data'; data.mkdir()
    models = [dict(id='A', title='发布权重直接推理', detail='原 RelateAnything · 无微调 · 无三维分支'),
              dict(id='B', title='二维微调', detail='原 RelateAnything · 160 步 · 无三维分支'),
              dict(id='C', title='三维适配微调', detail='同一 RelateAnything + 几何分支 · 160 步')]
    metrics = {'A': read_json(b['path']/'original-metrics.json'),
               'B': read_json(b['path']/'final-metrics.json'),
               'C': read_json(c['path']/'final-metrics.json')}
    args_b = b['provenance']['arguments']; scenes = []
    for manifest in args_b['train'] + args_b['validation']:
        scene = export_scene(manifest, data); sid = scene['id']
        original = read_json(b['path']/f'original-{sid}-graph.json')
        if not same_original(original, read_json(c['path']/f'original-{sid}-graph.json')):
            raise ValueError(f'Original A predictions differ between runs: {sid}')
        scene['models'] = {}
        from .counted_metrics import scene_counts
        source_scene=read_json(manifest)
        annotation=read_json(source_scene['annotation_path']) if 'annotation_path' in source_scene else None
        for model, run, tag in [('A', b, 'original'), ('B', b, 'final'), ('C', c, 'final')]:
            graph = read_json(run['path']/f'{tag}-{sid}-graph.json')
            counts,known=scene_counts(source_scene,graph['candidate_edges'],annotation)
            scene['known_pairs']=known
            scene['models'][model] = dict(predictions=graph['candidate_edges'], metrics=metrics[model][sid], counts=counts)
        write_json(data/f'{sid}.json', scene)
        scenes.append(dict(id=sid, split=scene['split'], nodes=len(scene['nodes']),
                           frames=len(scene['frames']), file=f'data/{sid}.json'))
    checks['matched_A_predictions'] = True
    index = dict(title='RGB → 3D Scene Graph · A/B/C', models=models, scenes=scenes, checks=checks,
                 loss={key: [{k: x[k] for k in ['step', 'loss_total']} for x in run['loss']]
                       for key, run in [('B', b), ('C', c)]},
                 metrics=metrics, comparison_directory=str(args.comparison),
                 protocol=dict(fixed_orientation=False,train_scenes=len(args_b['train']), validation_scenes=len(args_b['validation']),
                               lr=args_b['lr'], geometry_lr=c['provenance']['arguments']['geometry_lr'],
                               coordinates='IGGT 原生参考系；没有重力或绝对方向对齐',
                               scope='既有 GT 辅助筛选的预测实例子图；类别来自 GT 元数据',
                               score='RA 未校准分数；阈值只控制显示，非概率保证'))
    write_json(data/'index.json', index)
    write_json(args.comparison/'comparison-summary.json', dict(checks=checks, metrics=metrics))
    print(json.dumps(dict(output=str(args.output), checks=checks, scenes=scenes), ensure_ascii=False))


if __name__ == '__main__':
    main()
