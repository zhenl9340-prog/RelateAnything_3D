"""Mean uncalibrated logits, grouped by global directed instance IDs."""
import torch


def aggregate_records(records):
    if not records:
        raise ValueError('At least one view record (possibly empty) is required')
    scene = records[0]['scene_id']
    buckets, seen = {}, set()
    for record in records:
        if record['scene_id'] != scene:
            raise ValueError('Aggregate one scene at a time')
        if len(record['pair_ids']) != len(record['logits']) or len(record['logits']) != len(record['pair_logits']):
            raise ValueError('Record lengths disagree')
        for row, pair in enumerate(record['pair_ids'].tolist()):
            key = tuple(pair)
            occurrence = (record['view_id'], key)
            if occurrence in seen:
                raise ValueError('Duplicate directed pair within a view')
            seen.add(occurrence)
            buckets.setdefault(key, []).append((record, row))
    keys = sorted(buckets)
    if not keys:
        return dict(scene_id=scene, pair_ids=records[0]['pair_ids'].new_empty((0, 2)),
                    logits=records[0]['logits'][:0], pair_logits=records[0]['pair_logits'][:0],
                    evidence_view_ids=[])
    def mean(field, key):
        return torch.stack([record[field][row] for record, row in buckets[key]]).mean(0)
    return dict(scene_id=scene, pair_ids=records[0]['pair_ids'].new_tensor(keys),
                logits=torch.stack([mean('logits', key) for key in keys]),
                pair_logits=torch.stack([mean('pair_logits', key) for key in keys]),
                evidence_view_ids=[[record['view_id'] for record, _ in buckets[key]] for key in keys])
