"""Reuse saved RGB/instances and published A weights for a bounded rotation control."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image, ImageDraw
import torch
from .data import load_views
from .evaluate import evaluate_predictions
from .orientation import rotate_view, visibility_audit, reviewed_metrics, public_manifest_paths
from .run import cache_features, infer_scene, save_json


def prepare_real(source, annotations, cache, predicates):
    cache.mkdir(parents=True, exist_ok=False)
    masks = np.load(source/'instances/input_pixel_labels.npy')
    ids = np.load(source/'instances/instance_ids.npy')
    flat = np.load(source/'reconstruction/source_pixel_indices.npy')
    if not np.array_equal(masks.reshape(-1)[flat], ids):
        raise ValueError('Saved point/pixel IDs disagree')
    aligned = np.load(source/'reconstruction/points.npy')
    alignment = json.loads((source/'evaluation/alignment.json').read_text())
    inverse = np.asarray(alignment['inverse_matrix_4x4'])
    native = (aligned @ inverse[:3,:3].T + inverse[:3,3]).astype(np.float32)
    matrix = np.asarray(alignment['matrix_4x4'])
    roundtrip_error = float(np.abs(native @ matrix[:3,:3].T + matrix[:3,3] - aligned).max())
    if roundtrip_error > 1e-5:
        raise ValueError('Native-coordinate restoration failed')
    meta = json.loads((source/'provenance/image_transform.json').read_text())
    keys = (source/'inputs/frames.txt').read_text().splitlines()
    if len(keys) != len(masks) or len(keys) != len(meta['frames']) or meta['interpolation'] != 'PIL BICUBIC':
        raise ValueError('Unexpected saved image preprocessing')
    images = []
    for key, transform in zip(keys,meta['frames']):
        im = Image.open(source/'inputs'/key).convert('RGB')
        if list(im.size) != transform['original_size']:
            raise ValueError('Source image dimensions changed')
        im = im.resize(tuple(transform['resized_size']),Image.Resampling.BICUBIC).crop(tuple(transform['crop_box']))
        images.append(np.asarray(im,dtype=np.float32).transpose(2,0,1)/255)
    images = np.stack(images)
    if images.shape != (len(masks),3,*masks.shape[1:]):
        raise ValueError('RGB and instance mask grid mismatch')
    # Geometry and pixel masks alone choose input nodes. Labels are read afterwards.
    nodes, excluded = [], []
    for oid in sorted(int(i) for i in np.unique(ids) if i > 0):
        cloud = native[ids == oid]
        valid_roi = False
        for mask in masks:
            yy, xx = np.where(mask == oid)
            if len(xx) >= 20 and np.ptp(xx) >= 1 and np.ptp(yy) >= 1:
                valid_roi = True
                break
        if len(cloud) < 32 or not valid_roi or not np.isfinite(cloud).all() or np.ptp(cloud,axis=0).max() < 1e-6:
            excluded.append(oid)
            continue
        nodes.append(dict(pred_id=oid, gt_id=oid, label='prediction', bbox3d=[cloud.min(0).tolist(),cloud.max(0).tolist()]))
    annotation = json.loads(annotations.read_text())
    relations = [[p['source'],p['target'],p['predicate']] for p in annotation['pairs']
                 if p.get('predicate') is not None and p.get('loss_mask',True)]
    for n in nodes:
        n['display_label'] = annotation['objects'].get(str(n['pred_id']), 'unlabelled')
    for filename, value in [('images.npy',images),('instance_masks.npy',masks)]:
        np.save(cache/filename,value)
    scene = dict(scene_id='metacam_'+source.name, split='external_diagnostic',
                 source_prediction=str(cache), frame_ids=keys, classes=['prediction'], predicates=predicates,
                 nodes=nodes, relationships=relations, coordinate_frame='IGGT_native',
                 input_scope='all geometrically valid predicted instances; GT not used for selection',
                 annotation_path=str(annotations), annotation_sha256=hashlib.sha256(annotations.read_bytes()).hexdigest(),
                 source_package=str(source), excluded_input_ids=excluded, native_roundtrip_error=roundtrip_error)
    save_json(cache/'manifest.json',scene)
    save_json(cache/'annotation.json',annotation)
    return scene, annotation


def export_inputs(views, directory):
    directory.mkdir(parents=True, exist_ok=True)
    frames = []
    for vi, view in enumerate(views):
        im = Image.fromarray(np.rint(view['image'][0].permute(1,2,0).numpy()*255).clip(0,255).astype(np.uint8))
        im.save(directory/f'{vi}.jpg', quality=90)
        frames.append(dict(view_id=view['view_id'], image=f'{vi}.jpg', ids=view['global_ids'].tolist(), boxes=view['boxes'][0].tolist()))
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('/mnt/nfs_a/lingzhen/SSG/RelateAnything_3D'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=args.resume)
    torch.set_num_threads(4)
    torch.manual_seed(2021)
    if args.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.12)
    started = time.time()
    scenes = [(json.loads(p.read_text()),None) for p in public_manifest_paths(args.root)]
    rgb2 = args.root.parent/'RGB2SSG'
    for name in ['meeting','conference_a','conference_b','robot_lobby']:
        cached = args.output/'prepared'/name
        if args.resume and (cached/'manifest.json').exists():
            scene = json.loads((cached/'manifest.json').read_text())
            if hashlib.sha256(Path(scene['annotation_path']).read_bytes()).hexdigest() != scene['annotation_sha256']:
                raise ValueError('Annotation changed since preparation')
            scenes.append((scene,json.loads((cached/'annotation.json').read_text())))
            continue
        scenes.append(prepare_real(rgb2/'deliverables/MetaCam_Showcase_20261026/scenes'/name,
                      rgb2/'metacam_sg_comparison/multiscene_20261026/dataset_v1'/name/'annotation.json',
                      args.output/'prepared'/name,scenes[0][0]['predicates']))
        print('prepared',name,flush=True)
    from relsgg import RelateAnything
    from relsgg.scoring import ScoreContract
    checkpoint = args.root.parent/'RelateAnything/checkpoints/relsgg-vits16plus/model.pth'
    api = RelateAnything.from_checkpoint(str(checkpoint), predicates=scenes[0][0]['predicates'], device=args.device, strict=True)
    model = api.model
    model.set_score_contract(ScoreContract())
    model.eval()
    result = dict(model='A: published RelateAnything ViT-S/16+; no training; no 3D branch',
                  checkpoint=str(checkpoint), predicates=scenes[0][0]['predicates'],
                  angles=[0,90,-90], angle_convention='positive is clockwise',
                  rotation='exact torch.rot90 on 448x448 model RGB; matching normalized 2D boxes; IDs and native 3D unchanged',
                  candidate_budgets=dict(geometry=model.sampler.geo_budget,final=model.sampler.final_budget), scenes=[], resumed_completed_scenes=[])
    for scene, annotation in scenes:
        sid = scene['scene_id']
        outdir = args.output/sid
        if args.resume and (outdir/'result.json').exists():
            saved = json.loads((outdir/'result.json').read_text())
            if saved['relationships'] != scene['relationships'] or saved['nodes'] != scene['nodes'] or set(saved['angles']) != {'0','90','-90'}:
                raise ValueError('Incompatible saved scene result')
            result['scenes'].append(saved)
            result['resumed_completed_scenes'].append(sid)
            print('reuse completed',sid,flush=True)
            continue
        outdir.mkdir(exist_ok=args.resume)
        views = load_views(scene)
        report = dict(scene_id=sid, split=scene['split'], visibility=visibility_audit(scene,views),
                      nodes=scene['nodes'], input_scope=scene.get('input_scope'),
                      relationships=scene['relationships'], annotation=annotation,
                      frames=export_inputs(views,outdir/'frames'), angles={})
        candidate_sets = []
        for angle in result['angles']:
            rotated = [rotate_view(view,angle) for view in views]
            cache_features(model,rotated,args.device)
            fused = infer_scene(model,rotated,args.device,False)
            scores = model.score_contract.scores(fused['logits'].float(),fused['pair_logits'].float())
            metrics, graph = evaluate_predictions(scene,fused,scores)
            if annotation is not None:
                metrics = reviewed_metrics(annotation,graph['candidate_edges'])
            else:
                if angle == 0:
                    old = json.loads((args.root/'outputs/adapt3d/comparison-20261029-01/B-2d'/f'original-{sid}-graph.json').read_text())
                    old_scores = {(r['subject_id'],r['object_id']):r['predicate_scores'] for r in old['candidate_edges']}
                    delta = max(abs(v-old_scores[(r['subject_id'],r['object_id'])][p]) for r in graph['candidate_edges'] for p,v in r['predicate_scores'].items())
                    if len(old_scores) != len(graph['candidate_edges']) or delta > 1e-5:
                        raise ValueError(f'Angle-0 baseline mismatch: {delta}')
                    report['baseline_max_score_delta'] = delta
            candidate_sets.append({tuple(p) for p in fused['pair_ids'].tolist()})
            report['angles'][str(angle)] = dict(metrics=metrics, candidate_edges=graph['candidate_edges'])
            print(json.dumps(dict(scene=sid,angle=angle,metrics=metrics)),flush=True)
            del rotated
        report['candidate_sets_identical_across_angles'] = all(s == candidate_sets[0] for s in candidate_sets)
        save_json(outdir/'result.json',report)
        result['scenes'].append(report)
        save_json(args.output/'summary.json',result)
    result['seconds'] = time.time()-started
    result['peak_gpu_mib'] = torch.cuda.max_memory_allocated()/2**20 if args.device == 'cuda' else None
    save_json(args.output/'summary.json',result)
    print('complete',result['seconds'],flush=True)


if __name__ == '__main__':
    main()
