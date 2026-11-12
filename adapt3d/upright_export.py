"""Export fixed-orientation matched results using the existing A/B/C viewer."""
import argparse
from pathlib import Path
import shutil
from .viewer_export import read_json,write_json,export_scene,read_run,validate_runs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--comparison',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    result=read_json(args.comparison/'joint-results.json')
    plan=result.get('plan',{})
    expected=sum(len(plan.get(k,[])) for k in ['train','validation','external'])
    if not result.get('completed') or len(result['scenes'])!=(expected or 6):raise ValueError('Joint evaluation is incomplete')
    b,c=[read_run(args.comparison/n) for n in ['B-2d','C-3d']]
    validate_runs(b,c)
    args.output.mkdir(parents=True,exist_ok=False)
    viewer=Path(__file__).resolve().parents[1]/'viewer'
    for name in ['index.html','style.css','provenance.css','app.js','core.mjs','objects-core.mjs','objects-ui.mjs']:
        shutil.copy2(viewer/name,args.output/name)
    data=args.output/'data';data.mkdir()
    entries=[]
    for item in result['scenes']:
        scene=export_scene(item['manifest'],data)
        for key in ['models','known_pairs','visibility','input_sha256']:
            if key in item:scene[key]=item[key]
        if len({m['input_sha256'] for m in scene['models'].values()})!=1:raise ValueError('Input mismatch')
        write_json(data/f'{scene["id"]}.json',scene)
        entries.append(dict(id=scene['id'],split=scene['split'],nodes=len(scene['nodes']),frames=len(scene['frames']),file=f'data/{scene["id"]}.json'))
    steps=result['checks']['steps']
    index=dict(title='A/B/C · 固定朝向与统一计分',checks=result['checks'],scenes=entries,summary=result.get('summary'),
               models=[dict(id='A',title='发布权重直接推理',detail='相同实例与8词候选 · 未微调'),
                       dict(id='B',title='二维微调 · 转正后重训',detail=f'发布权重起点 · {steps}步 · 无三维分支'),
                       dict(id='C',title='三维适配 · 转正后重训',detail=f'同一起点与{steps}步 · 加既有几何残差')],
               loss={key:[{k:x[k] for k in ['step','loss_total']} for x in run['loss']] for key,run in [('B',b),('C',c)]},
               comparison_directory=str(args.comparison),
               protocol=dict(fixed_orientation=True,train_scenes=len(plan.get('train',[])),validation_scenes=len(plan.get('validation',[])),external_scenes=len(plan.get('external',[])),lr=b['provenance']['arguments']['lr'],geometry_lr=c['provenance']['arguments']['geometry_lr'],
                   scope='每场景 A/B/C 输入和评分标签完全一致；公开数据沿用原GT匹配筛选，实机使用全部有效IGGT实例且未知对不计分',
                   coordinates='IGGT 原生坐标；仅RGB和二维框转正，无重力对齐',
                   score='未校准分数；主Top-1无阈值；候选覆盖由各模型实际选择决定'))
    write_json(data/'index.json',index)
    print(args.output)


if __name__=='__main__':
    main()
