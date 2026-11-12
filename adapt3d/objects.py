"""Decode existing object-alignment projections, without new learned parameters."""
import torch
import torch.nn.functional as F

UNKNOWN={None,'','unlabelled','unlabeled','unknown','prediction'}

def verify_object_vocabulary(model,embeddings):
    # load_state may resize W_obj on CPU when loading a CPU checkpoint.
    # Compare its values without changing model buffers or inference.
    torch.testing.assert_close(model.W_obj.detach().cpu(),embeddings.detach().cpu(),rtol=1e-5,atol=1e-6)

def gt_label(node):
    label=node.get('display_label',node.get('label'))
    return None if label in UNKNOWN else label

def object_logits(model,features,embeddings):
    w=F.normalize(embeddings.to(device=features.device,dtype=torch.float32),dim=-1)
    return sum(F.normalize(proj(features).float(),dim=-1)@w.T/model.config.infonce_temp
               for proj in (model.sub_text_proj,model.obj_text_proj))*.5

def fuse_objects(records,classes):
    values={};views={}
    for row in records:
        ids=row['ids']
        if len(ids)!=len(set(ids)):raise ValueError('Duplicate instance ID in one view')
        if row['logits'].shape!=(len(ids),len(classes)):raise ValueError('Object score shape mismatch')
        for oid,logits in zip(ids,row['logits']):
            values.setdefault(int(oid),[]).append(logits.detach().float().cpu())
            views.setdefault(int(oid),[]).append(row['view_id'])
    result={}
    for oid,rows in values.items():
        logits=torch.stack(rows).mean(0)
        if not torch.isfinite(logits).all():raise ValueError('Nonfinite object score')
        index=int(logits.argmax())
        result[oid]=dict(pred_label=classes[index],logits=logits.tolist(),
                        score=float(logits.softmax(-1)[index]),evidence_view_ids=views[oid])
    return result

def evaluate_objects(scene,predictions,edges,classes):
    nodes={n['pred_id']:n for n in scene['nodes']}
    truth={i:gt_label(n) for i,n in nodes.items()}
    known={i:label for i,label in truth.items() if label is not None}
    predicted={int(i):v['pred_label'] for i,v in predictions.items()}
    good={i for i,label in known.items() if predicted.get(i)==label}
    def count(ids):
        ids=set(ids);hit=len(good&ids)
        return dict(hit=hit,total=len(ids),covered=len(ids&set(predicted)),recall=hit/len(ids) if ids else None)
    obj=count(known);in_vocab={i for i,label in known.items() if label in classes}
    obj.update(unknown_gt=len(nodes)-len(known),oov_gt=len(known)-len(in_vocab),in_vocabulary=count(in_vocab),
               per_class={c:count([i for i,label in known.items() if label==c]) for c in sorted(set(known.values()))})
    edge={(e['subject_id'],e['object_id']):e['predicate'] for e in edges}
    def triplet(pool):
        eligible=[(s,o,p) for s,o,p in pool if truth.get(s) is not None and truth.get(o) is not None]
        hit=sum(s in good and o in good and edge.get((s,o))==p for s,o,p in eligible)
        return dict(hit=hit,total=len(eligible),recall=hit/len(eligible) if eligible else None,
                    excluded_unknown_gt=len(pool)-len(eligible),
                    oov_endpoint=sum(truth[s] not in classes or truth[o] not in classes for s,o,p in eligible))
    positive=[r for r in scene['relationships'] if r[2] not in [None,'none']]
    result=dict(objects=obj,triplet_semantic=triplet([r for r in positive if r[2]!='same part']),
                triplet_same_part=triplet([r for r in positive if r[2]=='same part']),triplet_combined=triplet(positive))
    full={tuple(r) for r in scene.get('gt_relationships',[]) if r[2] not in [None,'none','same part']}
    mapped={(nodes[s]['gt_id'],nodes[o]['gt_id'],p) for (s,o),p in edge.items()
            if s in good and o in good and p!='same part' and nodes[s].get('gt_id')!=nodes[o].get('gt_id')}
    result['full_gt_triplet']=dict(hit=len(mapped&full),total=len(full),recall=len(mapped&full)/len(full) if full else None)
    return result
