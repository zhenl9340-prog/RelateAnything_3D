"""Explicit positive denominators; fragments and unknown pairs stay separate."""


def ratio(a,b):
    return a/b if b else None


def counted_metrics(relationships, rows, threshold=.5, known_pairs=None):
    truth = {}
    for s,o,p in relationships:
        if p is None:
            continue
        if (s,o) in truth and truth[s,o] != p:
            raise ValueError('Conflicting single-label relation')
        truth[s,o] = p
    known = set(truth) if known_pairs is None else set(map(tuple,known_pairs))
    predicted = {(r['subject_id'],r['object_id']):r for r in rows}
    def count(pool):
        hit=sum(predicted.get(k,{}).get('predicate')==p for k,p in pool.items())
        return dict(hit=hit,total=len(pool),covered=sum(k in predicted for k in pool),recall=ratio(hit,len(pool)))
    positive={k:p for k,p in truth.items() if p != 'none'}
    accepted={k:r for k,r in predicted.items() if k in known and r['score']>=threshold}
    hit=sum(positive.get(k)==r['predicate'] for k,r in accepted.items())
    return dict(semantic=count({k:p for k,p in positive.items() if p!='same part'}),
                same_part=count({k:p for k,p in positive.items() if p=='same part'}), combined=count(positive),
                thresholded=dict(hit=hit,predicted=len(accepted),positive=len(positive),precision=ratio(hit,len(accepted)),recall=ratio(hit,len(positive))),
                ignored_prediction_pairs=sum(k not in known for k in predicted))


def scene_counts(scene, rows, annotation=None):
    ids=[n['pred_id'] for n in scene['nodes']]
    known=([(s,o) for s in ids for o in ids if s!=o] if annotation is None
           else [(p['source'],p['target']) for p in annotation['pairs'] if p.get('predicate') is not None and p.get('loss_mask',True)])
    result=counted_metrics(scene['relationships'],rows,known_pairs=known)
    if annotation is not None:
        approved=[[p['source'],p['target'],p['predicate']] for p in annotation['pairs']
                  if p.get('predicate') is not None and p.get('loss_mask',True) and p.get('human_approved_for_training',p.get('human_verified',False))]
        result['user_approved']=counted_metrics(approved,rows)
    mapping={n['pred_id']:n['gt_id'] for n in scene['nodes']}
    full={tuple(r) for r in scene.get('gt_relationships',[]) if r[2] not in ['same part','none']}
    mapped={(mapping[r['subject_id']],mapping[r['object_id']],r['predicate']) for r in rows if r['predicate']!='same part' and mapping[r['subject_id']]!=mapping[r['object_id']]}
    result['full_gt']=dict(hit=len(mapped&full),total=len(full),recall=ratio(len(mapped&full),len(full)))
    return result,known
