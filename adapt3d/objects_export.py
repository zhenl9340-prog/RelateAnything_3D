"""Reuse existing 46-scene media; export predicted nodes and separate GT fields."""
import copy
import shutil
from .objects_run import ROOT,SOURCE,OUTPUT
from .multiscene import read,write

def main():
    result=read(OUTPUT/'joint-results.json');assert result['completed']
    web=ROOT/'outputs/adapt3d/comparison-20261029-01/web'
    previous=web/'multiscene';target=web/'objects'
    target.mkdir(exist_ok=False);(target/'data').mkdir()
    for name in ['index.html','app.js','style.css','provenance.css','core.mjs','objects-core.mjs','objects-ui.mjs']:
        shutil.copy2(ROOT/'viewer'/name,target/name)
    index=read(previous/'data/index.json');assert index['checks']['steps']==1600
    assert {s['id'] for s in index['scenes']}=={s['scene_id'] for s in result['scenes']}
    for entry in result['scenes']:
        scene=read(previous/'data'/f'{entry["scene_id"]}.json')
        for k in ['A','B','C']:
            assert scene['models'][k]['predictions']==entry['models'][k]['predictions']
        scene['models']=entry['models'];scene['object_classes']=result['object_classes']
        for node in scene['nodes']:node['gt_label']=entry['node_gt'][str(node['pred_id'])]
        prefix='../../multiscene/data/'
        scene['cloud']=prefix+scene['cloud']
        for frame in scene['frames']:
            frame['image']=prefix+frame['image'];frame['mask']=prefix+frame['mask']
        write(target/'data'/f'{scene["id"]}.json',scene)
    index.update(summary=result['summary'],checks=result['checks'],object_decoder=result['decoder'],comparison_directory=str(OUTPUT))
    index['protocol']['object_readout']=True
    write(target/'data/index.json',index)
    html=(target/'index.html').read_text().replace('<div class="local">','<div class="local"><a href="../multiscene/">历史：仅关系评估</a>')
    (target/'index.html').write_text(html)
    print(target)

if __name__=='__main__':main()
