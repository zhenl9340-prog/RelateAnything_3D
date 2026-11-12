"""Attach predicted node semantics to the unchanged fixed-split relation results."""
from pathlib import Path
import copy
import torch
from relsgg import RelateAnything
from relsgg.checkpoint import load_state
from relsgg.scoring import ScoreContract
from relsgg.text.student import encode_texts_student
from .multiscene import ROOT,read,write,sha,aggregate_counts
from .data import load_views
from .run import cache_features,infer_scene
from .evaluate import evaluate_predictions
from .viewer_export import same_original
from .upright_compare import fingerprint
from .objects import object_logits,fuse_objects,evaluate_objects,gt_label,verify_object_vocabulary

SOURCE=ROOT/'outputs/adapt3d/multiscene-20261030-01'
OUTPUT=ROOT/'outputs/adapt3d/objects-20261030-01'

def summarize(result):
    summary={}
    metrics=['objects','triplet_semantic','triplet_same_part','triplet_combined','full_gt_triplet']
    for split in ['train','validation','external_diagnostic']:
        summary[split]={}
        for key in ['A','B','C']:
            entries=[s['models'][key] for s in result['scenes'] if s['split']==split]
            row=aggregate_counts([e['counts'] for e in entries])
            for metric in metrics:
                # Reuse independently tested micro/macro aggregator for each bucket.
                row[metric]=aggregate_counts([{'semantic':e['object_metrics'][metric]} for e in entries])['semantic']
            row['objects']['unknown_gt']=sum(e['object_metrics']['objects']['unknown_gt'] for e in entries)
            row['objects']['oov_gt']=sum(e['object_metrics']['objects']['oov_gt'] for e in entries)
            classes={c for e in entries for c in e['object_metrics']['objects']['per_class']}
            row['objects']['per_class']={c:aggregate_counts([{'semantic':e['object_metrics']['objects']['per_class'].get(c,dict(hit=0,total=0))} for e in entries])['semantic'] for c in sorted(classes)}
            summary[split][key]=row
    return summary

def main():
    OUTPUT.mkdir(parents=True,exist_ok=False)
    old=read(SOURCE/'joint-results.json');result=copy.deepcopy(old);plan=result['plan']
    for p,d in plan['manifest_sha256'].items():
        if sha(p)!=d:raise ValueError('Fixed manifest changed')
    scenes=[read(e['manifest']) for e in result['scenes']]
    classes=read(plan['train'][0])['classes'];assert len(classes)==20
    views=[load_views(s) for s in scenes]
    fingerprints=[fingerprint(v) for v in views]
    base=ROOT.parent/'RelateAnything/checkpoints/relsgg-vits16plus/model.pth'
    result['object_classes']=classes;result['source_comparison']=str(SOURCE)
    result['decoder']='existing sub/obj normalized projection cosine / original temperature; mean two projections then visible frames; 20-class argmax'
    result['object_checkpoints']={};result['completed']=False
    torch.set_num_threads(4);torch.manual_seed(2021)
    for key,folder,geometry in [('A',None,False),('B','B-2d',False),('C','C-3d',True)]:
        api=RelateAnything.from_checkpoint(str(base),predicates=scenes[0]['predicates'],device='cuda',strict=True)
        model=api.model;path=base if folder is None else SOURCE/folder/'adapted.pt'
        before_hash=sha(path)
        if folder:
            checkpoint=torch.load(path,map_location='cpu',weights_only=False)
            assert checkpoint['object_classes']==classes and checkpoint['step']==1600
            if geometry:model.enable_geometry3d()
            load_state(model,checkpoint['model'],strict=True);model.vocab_head.is_reparameterized=False
        w=torch.nn.functional.normalize(encode_texts_student(classes,api.text_student,templates=['{p}'],device='cuda').float(),dim=-1).to('cuda')
        if folder:verify_object_vocabulary(model,w)
        model.set_score_contract(ScoreContract());model.eval()
        result['object_checkpoints'][key]=dict(path=str(path),sha256=before_hash,geometry=geometry)
        with torch.no_grad():
            for i,(scene,v,entry) in enumerate(zip(scenes,views,result['scenes'])):
                assert fingerprint(v)==fingerprints[i]
                cache_features(model,v,'cuda');records=[]
                for view in v:
                    features=model.spatial_pool(view['features'].to('cuda'),view['boxes'].to('cuda'))
                    logits=object_logits(model,features,w)[0]
                    records.append(dict(view_id=view['view_id'],ids=view['global_ids'].tolist(),logits=logits))
                predictions=fuse_objects(records,classes)
                row=entry['models'][key];row['objects']=predictions
                row['object_metrics']=evaluate_objects(scene,predictions,row['predictions'],classes)
                entry['node_gt']={n['pred_id']:gt_label(n) for n in scene['nodes']}
                entry['object_input_sha256']=fingerprints[i]
                # Verify the new readout has not changed the original relation path.
                if i==0:
                    fused=infer_scene(model,v,'cuda',geometry)
                    scores=model.score_contract.scores(fused['logits'].float(),fused['pair_logits'].float())
                    _,graph=evaluate_predictions(scene,fused,scores)
                    if not same_original(graph,dict(candidate_edges=row['predictions'])):raise ValueError('Relation regression')
                print(f'{key} {scene["scene_id"]}: object {row["object_metrics"]["objects"]["hit"]}/{row["object_metrics"]["objects"]["total"]}',flush=True)
        if sha(path)!=before_hash:raise ValueError('Checkpoint changed during evaluation')
        del model,api
        if folder:del checkpoint
        torch.cuda.empty_cache()
    for original,current in zip(old['scenes'],result['scenes']):
        for k in ['A','B','C']:
            assert original['models'][k]['predictions']==current['models'][k]['predictions']
            assert original['models'][k]['counts']==current['models'][k]['counts']
    result['summary']=summarize(result)
    result['checks'].update(object_readout_without_retraining=True,unchanged_relation_results=True,
        relation_reinference_checked_per_model=True,matched_object_inputs=True)
    result['completed']=True
    write(OUTPUT/'joint-results.json',result);write(OUTPUT/'summary.json',result['summary'])
    print(result['summary']['validation'],flush=True)

if __name__=='__main__':main()
