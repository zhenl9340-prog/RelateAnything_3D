"""Inference-only orientation and visibility diagnostics; no model changes."""
from collections import Counter
import json
from pathlib import Path
import torch


def public_manifest_paths(root):
    provenance = json.loads((Path(root)/'outputs/adapt3d/comparison-20261029-01/B-2d/provenance.json').read_text())
    args = provenance['arguments']
    return sorted(Path(p) for p in args['train'] + args['validation'])


def rotate_view(view, clockwise_degrees):
    if clockwise_degrees not in (0, 90, -90):
        raise ValueError('Only exact quarter-turn controls are supported')
    result = {k: v for k, v in view.items() if k != 'features'}
    result['image'] = torch.rot90(view['image'], -clockwise_degrees // 90, (-2, -1)).contiguous()
    boxes = view['boxes'].clone()
    if clockwise_degrees:
        cx, cy, w, h = view['boxes'].unbind(-1)
        boxes = torch.stack((1-cy, cx, h, w) if clockwise_degrees == 90 else (cy, 1-cx, h, w), -1)
    result['boxes'] = boxes
    return result


def ratio(a, b):
    return a / b if b else None


def visibility_audit(scene, views):
    coframes, areas, touching = {}, [], 0
    for view in views:
        ids = view['global_ids'].tolist()
        for s in ids:
            for o in ids:
                if s != o:
                    coframes.setdefault((s, o), []).append(view['view_id'])
        boxes = view['boxes'][0]
        areas.extend((boxes[:, 2] * boxes[:, 3]).tolist())
        lo, hi = boxes[:, :2] - boxes[:, 2:]/2, boxes[:, :2] + boxes[:, 2:]/2
        touching += int(((lo <= 1e-6).any(-1) | (hi >= 1-1e-6).any(-1)).sum())
    truth = {(s, o): p for s, o, p in scene['relationships'] if p != 'none'}
    mapping = {n['pred_id']: n['gt_id'] for n in scene['nodes'] if n.get('gt_id') is not None}
    full_gt = {tuple(r) for r in scene.get('gt_relationships', []) if r[2] not in ('none', 'same part')}
    gtids = set(mapping.values())
    mapped_pairs = {(mapping[s], mapping[o]) for s, o in coframes if s in mapping and o in mapping}
    represented = {r for r in full_gt if r[0] in gtids and r[1] in gtids}
    reachable = {r for r in represented if r[:2] in mapped_pairs}
    return dict(input_nodes=len(scene['nodes']), mapped_unique_gt_nodes=len(gtids), views=len(views),
                coview_pairs=len(coframes), positive_pairs=len(truth),
                positive_coview_coverage=ratio(sum(p in coframes for p in truth), len(truth)),
                positive_pair_coview_counts=[dict(subject_id=s, object_id=o, predicate=p,
                    frames=coframes.get((s,o), [])) for (s,o),p in truth.items()],
                full_gt_semantic_facts=len(full_gt), full_gt_represented_facts=len(represented),
                full_gt_coview_reachable_facts=len(reachable), full_gt_coview_ceiling=ratio(len(reachable),len(full_gt)),
                roi_count=len(areas), edge_touching_rois=touching, edge_touching_fraction=ratio(touching,len(areas)),
                tiny_roi_fraction=ratio(sum(a < .01 for a in areas),len(areas)),
                caveat='Co-view does not prove contact visibility; edge-touching is only a truncation proxy.')


def reviewed_metrics(annotation, rows, threshold=.5):
    # MetaCam versions use two names for human approval. Null labels always stay unknown.
    labelled = {(p['source'], p['target']): p for p in annotation['pairs']
                if p.get('predicate') is not None and p.get('loss_mask', True)}
    predictions = {(r['subject_id'], r['object_id']): r for r in rows}
    def score(pool):
        positive = {key: p['predicate'] for key,p in pool.items() if p['predicate'] != 'none'}
        accepted = {key: r for key,r in predictions.items() if key in pool and r['score'] >= threshold}
        hits = sum(predictions.get(key, {}).get('predicate') == p for key,p in positive.items())
        threshold_hits = sum(positive.get(key) == r['predicate'] for key,r in accepted.items())
        counts = Counter(positive.values())
        return dict(labelled_pairs=len(pool), positive_pairs=len(positive), top1_hits=hits,
                    positive_R_at_1=ratio(hits,len(positive)),
                    candidate_positive_recall=ratio(sum(key in predictions for key in positive),len(positive)),
                    thresholded_precision=ratio(threshold_hits,len(accepted)),
                    thresholded_recall=ratio(threshold_hits,len(positive)),
                    per_predicate={p: dict(gt=n, hit=sum(predictions.get(k,{}).get('predicate')==p for k,q in positive.items() if q==p)) for p,n in counts.items()})
    approved = {key:p for key,p in labelled.items() if p.get('human_approved_for_training',p.get('human_verified',False))}
    return dict(reviewed=score(labelled), user_approved=score(approved),
                ignored_prediction_pairs=sum(key not in labelled for key in predictions),
                unknown_annotation_pairs=sum(p.get('predicate') is None or not p.get('loss_mask',True) for p in annotation['pairs']),
                label_scope='All explicit annotation pairs, including outside the old 3D candidate graph; unknown excluded',
                threshold=threshold, threshold_is_calibrated=False)
