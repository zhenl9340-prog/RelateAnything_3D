import pytest


def test_selection_is_group_disjoint_deterministic_and_keeps_holdout():
    from adapt3d.multiscene import select_scenes
    groups={'a':'g1','a2':'g1','b':'g2','c':'g3','v':'g4','leak':'g4','t':'g5'}
    splits={'train':['a','a2','b','c','leak'],'validation':['v'],'test':['t']}
    chosen=select_scenes(splits,groups,3,1,preferred_validation='v')
    assert len(chosen['train'])==3 and chosen['validation']==['v']
    assert 'leak' not in chosen['train']
    assert len({groups[x] for x in chosen['train']})==3
    assert chosen==select_scenes({k:list(reversed(v)) for k,v in splits.items()},groups,3,1,preferred_validation='v')


def test_selection_rejects_missing_group_or_insufficient_independent_rooms():
    from adapt3d.multiscene import select_scenes
    with pytest.raises(ValueError,match='group'):
        select_scenes({'train':['a'],'validation':['v'],'test':[]},{'v':'g'},1,1)
    with pytest.raises(ValueError,match='independent'):
        select_scenes({'train':['a','b'],'validation':['v'],'test':[]},{'a':'g','b':'g','v':'v'},2,1)


def test_aggregate_counts_uses_micro_and_macro_and_keeps_empty_unscored():
    from adapt3d.multiscene import aggregate_counts
    out=aggregate_counts([{'semantic':{'hit':1,'total':2},'same_part':{'hit':0,'total':0}},
                          {'semantic':{'hit':1,'total':8},'same_part':{'hit':0,'total':0}}])
    assert out['semantic']=={'hit':2,'total':10,'micro':.2,'macro':.3125,'scored_scenes':2}
    assert out['same_part']['micro'] is None and out['same_part']['macro'] is None


def test_export_accepts_plan_size_and_records_actual_training_budget(tmp_path,monkeypatch):
    import json,sys
    from adapt3d import upright_export as export
    source=tmp_path/'run';source.mkdir();destination=tmp_path/'web'
    plan=dict(train=['t.json'],validation=['v.json'],external=[])
    scenes=[dict(scene_id=s,manifest=p,models={k:dict(input_sha256='same') for k in ['A','B','C']},
                 known_pairs=[],input_sha256='same') for s,p in [('t','t.json'),('v','v.json')]]
    (source/'joint-results.json').write_text(json.dumps(dict(completed=True,scenes=scenes,plan=plan,checks={'steps':1600},summary={'validation':{}})))
    monkeypatch.setattr(export,'read_run',lambda p:dict(loss=[],provenance={'arguments':dict(lr=1e-5,geometry_lr=1e-4,steps=1600)}))
    monkeypatch.setattr(export,'validate_runs',lambda b,c:{})
    monkeypatch.setattr(export,'export_scene',lambda p,d:dict(id=p[0],split='train' if p[0]=='t' else 'validation',nodes=[],frames=[]))
    monkeypatch.setattr(sys,'argv',['export','--comparison',str(source),'--output',str(destination)])
    export.main()
    index=json.loads((destination/'data/index.json').read_text())
    assert len(index['scenes'])==2
    assert index['protocol']['train_scenes']==1 and index['protocol']['validation_scenes']==1
    assert '1600' in index['models'][1]['detail']
    assert index['summary']=={'validation':{}}
