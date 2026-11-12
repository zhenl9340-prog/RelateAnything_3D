"""Instance-ID relation metrics, explicitly separate from object-class SG metrics."""
from collections import Counter


def evaluate_predictions(scene, fused, scores, threshold=.5):
    names = scene['predicates']
    truth = {(s, o): p for s, o, p in scene['relationships'] if p != 'none'}
    mapping = {n['pred_id']: n['gt_id'] for n in scene['nodes']}
    positive_counts = Counter(truth.values())
    correct_counts = Counter()
    predicted, accepted, rows, candidates = {}, {}, [], []
    for i, pair in enumerate(fused['pair_ids'].tolist()):
        sub, obj = pair
        values = scores[i].detach().float().cpu()
        best = int(values.argmax())
        name, score = names[best], float(values[best])
        predicted[sub, obj] = name
        if truth.get((sub, obj)) == name:
            correct_counts[name] += 1
        row = dict(subject_id=sub, object_id=obj, predicate=name, score=score,
                   predicate_scores=dict(zip(names, values.tolist())),
                   evidence_view_ids=fused['evidence_view_ids'][i])
        candidates.append(row)
        if score >= threshold:
            accepted[sub, obj] = name
            rows.append(row)
    selected = set(predicted)
    gt = {(s, o, p) for s, o, p in scene.get('gt_relationships', []) if p not in ['none', 'same part']}
    gt_predictions = {(mapping[s], mapping[o], p) for (s, o), p in predicted.items()
                      if p != 'same part' and mapping[s] != mapping[o]}
    semantic = {pair: p for pair, p in truth.items() if p != 'same part'}
    ratio = lambda a, b: a / b if b else None
    hit = sum(truth.get(pair) == p for pair, p in accepted.items())
    metrics = dict(n_nodes=len(scene['nodes']), n_source_positive_edges=len(truth),
                   n_selected_pairs=len(selected),
                   candidate_positive_recall=ratio(len(selected & truth.keys()), len(truth)),
                   positive_R_at_1=ratio(sum(correct_counts.values()), len(truth)),
                   semantic_R_at_1=ratio(sum(predicted.get(pair) == p for pair, p in semantic.items()), len(semantic)),
                   positive_mR_at_1=ratio(sum(correct_counts[p]/n for p, n in positive_counts.items()), len(positive_counts)),
                   unique_GT_semantic_any_fragment_recall=ratio(len(gt & gt_predictions), len(gt)),
                   n_full_GT_semantic_facts=len(gt),
                   thresholded_precision=ratio(hit, len(accepted)), thresholded_recall=ratio(hit, len(truth)),
                   threshold=threshold, threshold_is_calibrated=False,
                   per_predicate={p: dict(gt=n, hit=correct_counts[p], recall=correct_counts[p]/n)
                                  for p, n in positive_counts.items()})
    graph = dict(scene_id=scene['scene_id'], nodes=scene['nodes'], edges=rows, candidate_edges=candidates,
                 node_label_source='GT supervision metadata, not object predictions',
                 coordinate_frame='IGGT_native', score_semantics='uncalibrated RA sigmoid score',
                 scope='inherited supervised predicted-instance graph',
                 uncovered_positive_pairs=[list(pair) for pair in truth if pair not in selected])
    return metrics, graph
