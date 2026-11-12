"""Prepare fixed-orientation manifests and compare matched A/B/C checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False))


def prepare(root,output):
    output.mkdir(parents=True,exist_ok=False)
    folder=output/'manifests';folder.mkdir()
    original=read(root/'outputs/adapt3d/comparison-20261029-01/B-2d/provenance.json')['arguments']
    plan=dict(train=[],validation=[],external=[])
    for split in ['train','validation']:
        for path in original[split]:
            s=read(path);s['rgb_clockwise_degrees']=90
            s['input_provenance']=dict(boxes='RGB2SSG outputs/comparison20/data/iggt/proposals.h5 中已有 IGGT 实例 ROI；非 YOLO，非新画框',
                labels='RGB2SSG outputs/comparison20/data/iggt/relationships.h5：既有 IGGT→GT 映射继承关系；same part 为同一 GT 的片段关联',
                rgb=str(Path(s['source_prediction'])/'images.npy'),selection='沿用之前 GT 匹配筛选的实例子图',
                annotation_status='公开 GT 继承 + 自动生成片段关联',orientation='顺时针 90° 转正，RGB/二维框同步；三维坐标不变')
            p=folder/f'{s["scene_id"]}.json';write(p,s);plan[split].append(str(p))
    for name in ['meeting','conference_a','conference_b','robot_lobby']:
        s=read(root/'outputs/adapt3d/orientation-20261029-01/prepared'/name/'manifest.json')
        if hashlib.sha256(Path(s['annotation_path']).read_bytes()).hexdigest()!=s['annotation_sha256']:
            raise ValueError('MetaCam annotation changed')
        s['rgb_clockwise_degrees']=0
        s['input_provenance']=dict(boxes=str(Path(s['source_package'])/'instances/input_pixel_labels.npy')+'：已有 IGGT mask 的外接框，非 YOLO',
            labels=s['annotation_path'],rgb=str(Path(s['source_prediction'])/'images.npy'),
            selection='全部符合几何/ROI有效性的 IGGT 实例；标签仅评分，不筛输入节点',
            annotation_status='混合：8条用户确认正关系 + 3条辅助草稿' if name=='meeting' else '辅助视觉草稿，尚无字段标记为人工确认的正关系',
            orientation='原始方向，不旋转')
        p=folder/f'{s["scene_id"]}.json';write(p,s);plan['external'].append(str(p))
    write(output/'plan.json',plan)
    print(json.dumps(plan),flush=True)


def fingerprint(views):
    digest=hashlib.sha256()
    for v in views:
        digest.update(str(v['view_id']).encode())
        for k in ['image','boxes','global_ids','boxes3d','scene_scale']:
            t=v[k].contiguous().cpu();digest.update(f'{k}:{t.dtype}:{tuple(t.shape)}'.encode());digest.update(t.numpy().tobytes())
    return digest.hexdigest()


def evaluate(root,output):
    import torch
    from relsgg import RelateAnything
    from relsgg.checkpoint import load_state
    from relsgg.scoring import ScoreContract
    from .data import load_views
    from .run import cache_features,infer_scene
    from .evaluate import evaluate_predictions
    from .counted_metrics import scene_counts
    from .orientation import visibility_audit
    from .viewer_export import read_run,validate_runs,same_original
    torch.set_num_threads(4);torch.manual_seed(2021)
    torch.cuda.set_per_process_memory_fraction(.15)
    b,c=[read_run(output/n) for n in ['B-2d','C-3d']]
    checks=validate_runs(b,c)
    plan=read(output/'plan.json');paths=sum([plan[k] for k in ['train','validation','external']],[])
    scenes=[read(p) for p in paths];views=[load_views(s) for s in scenes]
    vocab=scenes[0]['predicates'];base=root.parent/'RelateAnything/checkpoints/relsgg-vits16plus/model.pth'
    if any(s['predicates']!=vocab for s in scenes):raise ValueError('Vocabulary mismatch')
    result=dict(checks=checks,scenes=[],models={},predicates=vocab,plan=plan)
    for s,v,p in zip(scenes,views,paths):
        result['scenes'].append(dict(scene_id=s['scene_id'],manifest=p,split=s['split'],input_sha256=fingerprint(v),
                                    visibility=visibility_audit(s,v),models={}))
    for key,folder,geometry in [('A',None,False),('B','B-2d',False),('C','C-3d',True)]:
        model=RelateAnything.from_checkpoint(str(base),predicates=vocab,device='cuda',strict=True).model
        if folder:
            checkpoint=torch.load(output/folder/'adapted.pt',map_location='cpu',weights_only=False)
            if geometry:model.enable_geometry3d()
            load_state(model,checkpoint['model'],strict=True)
            model.vocab_head.is_reparameterized=False
        model.set_score_contract(ScoreContract());model.eval()
        result['models'][key]=dict(checkpoint=str(output/folder/'adapted.pt') if folder else str(base),geometry3d=geometry)
        for scene,v,entry in zip(scenes,views,result['scenes']):
            assert fingerprint(v)==entry['input_sha256']
            cache_features(model,v,'cuda')
            fused=infer_scene(model,v,'cuda',geometry)
            scores=model.score_contract.scores(fused['logits'].float(),fused['pair_logits'].float())
            _,graph=evaluate_predictions(scene,fused,scores)
            annotation=read(scene['annotation_path']) if 'annotation_path' in scene else None
            counts,known=scene_counts(scene,graph['candidate_edges'],annotation)
            entry['models'][key]=dict(predictions=graph['candidate_edges'],counts=counts,input_sha256=entry['input_sha256'])
            entry['known_pairs']=known
            if key=='A':
                previous=read(root/'outputs/adapt3d/orientation-20261029-01'/scene['scene_id']/'result.json')['angles'][str(scene['rgb_clockwise_degrees'])]
                if not same_original(graph,previous):raise ValueError('A does not reproduce preceding fixed-angle diagnostic')
                entry['A_matches_orientation']=True
            elif scene['split'] in ['train','validation']:
                if not same_original(graph,read(output/folder/f'final-{scene["scene_id"]}-graph.json')):
                    raise ValueError('Reloaded model differs from final training evaluation')
            print(json.dumps(dict(model=key,scene=scene['scene_id'],counts=counts)),flush=True)
        del model
        if folder:del checkpoint
        torch.cuda.empty_cache()
    result['checks'].update(matched_A_predictions=True,matched_inputs_all_scenes=True,matched_evaluation_all_scenes=True)
    result['completed']=True
    write(output/'joint-results.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','evaluate'])
    p.add_argument('--root',type=Path,default=Path('/mnt/nfs_a/lingzhen/SSG/RelateAnything_3D'))
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    (prepare if a.stage=='prepare' else evaluate)(a.root,a.output)
