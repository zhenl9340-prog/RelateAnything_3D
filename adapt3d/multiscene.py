"""Fixed room-disjoint public subset, unchanged trainer, and counted comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

ROOT=Path('/mnt/nfs_a/lingzhen/SSG/RelateAnything_3D')
RGB=ROOT.parent/'RGB2SSG'

def read(path):
    return json.loads(Path(path).read_text())

def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def select_scenes(splits,groups,n_train,n_validation,seed=2021,preferred_validation=None):
    if any(s not in groups for values in splits.values() for s in values):
        raise ValueError('Missing official room group')
    if set(splits['train']) & set(splits['validation']):
        raise ValueError('Scene overlap')
    forbidden={groups[s] for k in ['validation','test'] for s in splits.get(k,[])}
    rng=random.Random(seed)
    def pick(ids,n,excluded,preferred=None):
        candidates=sorted(set(ids));rng.shuffle(candidates)
        if preferred in candidates:
            candidates.remove(preferred);candidates.insert(0,preferred)
        chosen=[];seen=set(excluded)
        for sid in candidates:
            if groups[sid] in seen:continue
            seen.add(groups[sid]);chosen.append(sid)
            if len(chosen)==n:return chosen
        raise ValueError('Insufficient independent rooms')
    validation=pick(splits['validation'],n_validation,{groups[s] for s in splits.get('test',[])},preferred_validation)
    train=pick(splits['train'],n_train,forbidden)
    return dict(train=train,validation=validation)

def aggregate_counts(rows):
    out={}
    for key in ['semantic','same_part','combined','full_gt']:
        buckets=[r[key] for r in rows if key in r]
        hit=sum(r['hit'] for r in buckets);total=sum(r['total'] for r in buckets)
        recalls=[r['hit']/r['total'] for r in buckets if r['total']]
        out[key]=dict(hit=hit,total=total,micro=hit/total if total else None,
                      macro=sum(recalls)/len(recalls) if recalls else None,scored_scenes=len(recalls))
    return out

def prepare(output):
    metadata=ROOT.parent/'3DSSG-training/upstream/files/3RScan.json'
    groups={}
    for row in read(metadata):
        for sid in [row['reference']]+[s['reference'] for s in row['scans']]:
            if sid in groups and groups[sid]!=row['reference']:raise ValueError('Conflicting room group')
            groups[sid]=row['reference']
    base=RGB/'outputs/comparison20/data/splits'
    splits={k:(base/f'{k}_scans.txt').read_text().split() for k in ['train','validation','test']}
    selected=select_scenes(splits,groups,32,10,preferred_validation='0ad2d386-79e2-2212-9b40-43d081db442a')
    output.mkdir(parents=True,exist_ok=False);(output/'manifests').mkdir()
    plan=dict(train=[],validation=[],external=[],steps=1600,seed=2021,room_groups={},
              sources={str(p):sha(p) for p in [metadata]+[base/f'{k}_scans.txt' for k in splits]},
              selection='seed2021; one scan per room; train excludes all inherited validation/test rooms',
              checkpoint_selection='fixed final step; no validation selection')
    template=read(ROOT/'outputs/adapt3d/upright-20261029-01/manifests/0cac7580-8d6f-2d13-8c9d-d45247b5244b.json')['input_provenance']
    for split,ids in selected.items():
        for sid in ids:
            scene=read(ROOT/'outputs/adapt3d/public-all-20261030'/f'{sid}.json')
            assert scene['split']==split
            scene['source_prediction']=scene['source_prediction'].replace('/workspace/',str(RGB)+'/')
            source=Path(scene['source_prediction'])
            for filename in ['images.npy','scene_manifest.json']:
                if not (source/filename).is_file():raise FileNotFoundError(source/filename)
            if sha(source/'scene_manifest.json')!=scene['source_manifest_sha256']:raise ValueError('Source changed')
            scene['rgb_clockwise_degrees']=90;scene['room_group']=groups[sid]
            scene['input_provenance']=dict(template,rgb=str(source/'images.npy'))
            p=output/'manifests'/f'{sid}.json';write(p,scene);plan[split].append(str(p));plan['room_groups'][sid]=groups[sid]
    old=read(ROOT/'outputs/adapt3d/upright-20261029-01/plan.json')
    for source in old['external']:
        scene=read(source)
        assert sha(scene['annotation_path'])==scene['annotation_sha256']
        p=output/'manifests'/f'{scene["scene_id"]}.json';write(p,scene);plan['external'].append(str(p))
    plan['manifest_sha256']={p:sha(p) for key in ['train','validation','external'] for p in plan[key]}
    write(output/'plan.json',plan)
    print(json.dumps({k:len(plan[k]) for k in ['train','validation','external']}),flush=True)

def train(output):
    plan=read(output/'plan.json')
    for p,digest in plan['manifest_sha256'].items():
        if sha(p)!=digest:raise ValueError('Frozen manifest changed')
    for mode,name in [('2d','B-2d'),('3d','C-3d')]:
        with (output/f'{name}.log').open('w') as log:
            subprocess.run([sys.executable,'-u','-m','adapt3d.run','--train',*plan['train'],
                '--validation',*plan['validation'],'--mode',mode,'--steps',str(plan['steps']),
                '--eval-every','800','--max-seconds','14400','--output',str(output/name)],
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)

def evaluate(output):
    from .viewer_export import read_run,validate_runs,same_original
    from .counted_metrics import scene_counts
    plan=read(output/'plan.json');b,c=[read_run(output/n) for n in ['B-2d','C-3d']]
    checks=validate_runs(b,c)
    for p,digest in plan['manifest_sha256'].items():
        if sha(p)!=digest:raise ValueError('Frozen manifest changed')
    assert b['provenance']['arguments']['train']==plan['train']
    assert b['provenance']['arguments']['validation']==plan['validation']
    trained={r['scene_id'] for r in b['loss']}
    expected={read(p)['scene_id'] for p in plan['train']}
    if trained!=expected:raise ValueError('Not all selected scenes received training')
    result=dict(plan=plan,checks=checks,scenes=[],completed=False)
    # Reuse already evaluated public graphs; avoid another whole public inference.
    for path in plan['train']+plan['validation']:
        scene=read(path);sid=scene['scene_id']
        a=read(output/'B-2d'/f'original-{sid}-graph.json')
        if not same_original(a,read(output/'C-3d'/f'original-{sid}-graph.json')):raise ValueError('A mismatch')
        entry=dict(scene_id=sid,manifest=path,split=scene['split'],models={},input_sha256=sha(path))
        for key,folder,tag in [('A','B-2d','original'),('B','B-2d','final'),('C','C-3d','final')]:
            graph=read(output/folder/f'{tag}-{sid}-graph.json')
            counts,known=scene_counts(scene,graph['candidate_edges'])
            entry['models'][key]=dict(predictions=graph['candidate_edges'],counts=counts,input_sha256=sha(path))
            entry['known_pairs']=known
        result['scenes'].append(entry)
    # External labels never enter training. Use the existing inference path.
    import torch
    from relsgg import RelateAnything
    from relsgg.checkpoint import load_state
    from relsgg.scoring import ScoreContract
    from .data import load_views
    from .run import cache_features,infer_scene
    from .evaluate import evaluate_predictions
    from .upright_compare import fingerprint
    torch.set_num_threads(4);torch.manual_seed(2021)
    external=[read(p) for p in plan['external']];views=[load_views(s) for s in external]
    entries=[dict(scene_id=s['scene_id'],manifest=p,split=s['split'],models={},input_sha256=fingerprint(v))
             for p,s,v in zip(plan['external'],external,views)]
    base=ROOT.parent/'RelateAnything/checkpoints/relsgg-vits16plus/model.pth'
    for key,folder,geometry in [('A',None,False),('B','B-2d',False),('C','C-3d',True)]:
        model=RelateAnything.from_checkpoint(str(base),predicates=external[0]['predicates'],device='cuda',strict=True).model
        if folder:
            checkpoint=torch.load(output/folder/'adapted.pt',map_location='cpu',weights_only=False)
            if geometry:model.enable_geometry3d()
            load_state(model,checkpoint['model'],strict=True);model.vocab_head.is_reparameterized=False
        model.set_score_contract(ScoreContract());model.eval()
        for scene,v,entry in zip(external,views,entries):
            assert fingerprint(v)==entry['input_sha256']
            cache_features(model,v,'cuda');fused=infer_scene(model,v,'cuda',geometry)
            scores=model.score_contract.scores(fused['logits'].float(),fused['pair_logits'].float())
            _,graph=evaluate_predictions(scene,fused,scores)
            counts,known=scene_counts(scene,graph['candidate_edges'],read(scene['annotation_path']))
            entry['models'][key]=dict(predictions=graph['candidate_edges'],counts=counts,input_sha256=entry['input_sha256'])
            entry['known_pairs']=known
            print(json.dumps(dict(model=key,scene=scene['scene_id'],counts=counts)),flush=True)
        del model
        if folder:del checkpoint
        torch.cuda.empty_cache()
    result['scenes']+=entries
    result['checks'].update(matched_A_predictions=True,matched_inputs_all_scenes=True,matched_evaluation_all_scenes=True,
        trained_scene_count=len(trained),room_disjoint=True,public_input_check='identical frozen manifests/source checksums; per-view metadata identical')
    if b['provenance']['views']!=c['provenance']['views']:raise ValueError('Different view inputs')
    result['summary']={split:{key:aggregate_counts([s['models'][key]['counts'] for s in result['scenes'] if s['split']==split])
                              for key in ['A','B','C']} for split in ['train','validation','external_diagnostic']}
    result['completed']=True;write(output/'joint-results.json',result);write(output/'summary.json',result['summary'])
    print(json.dumps(result['summary']),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','train','evaluate']);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();globals()[args.stage](args.output)
