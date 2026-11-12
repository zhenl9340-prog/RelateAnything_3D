"""Export existing comparison20 graphs. Run in the existing RGB2SSG environment."""
import argparse
import ast
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def graph(file, scene_id):
    return ast.literal_eval(file[scene_id][0].decode('utf-8'))


def main():
    import h5py
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rgb-root', type=Path, default=Path('/mnt/nfs_a/lingzhen/SSG/RGB2SSG'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scene', action='append', help='Repeat to export selected train/validation scenes')
    args = parser.parse_args()
    base = args.rgb_root / 'outputs/comparison20/data'
    splits = {split: (base / f'splits/{split}_scans.txt').read_text().split() for split in ['train', 'validation']}
    names = {key: (base / 'iggt' / f'{key}.txt').read_text().splitlines() for key in ['classes', 'relationships']}
    names = {key: [x.strip() for x in value if x.strip()] for key, value in names.items()}
    assert len(names['classes']) == 20 and len(names['relationships']) == 8
    assert 'none' not in names['relationships'] and 'same part' in names['relationships']
    selected = args.scene or [sid for ids in splits.values() for sid in ids]
    args.output.mkdir(parents=True, exist_ok=True)
    sources = {str(base / relative): digest(base / relative) for relative in [
        'iggt/relationships.h5', 'iggt/proposals.h5', 'iggt/classes.txt', 'iggt/relationships.txt',
        'splits/train_scans.txt', 'splits/validation_scans.txt']}
    results = []
    with h5py.File(base / 'iggt/relationships.h5', 'r') as graphs, h5py.File(base / 'iggt/proposals.h5', 'r') as proposals, h5py.File(base / 'gt/relationships.h5', 'r') as gt:
        for sid in selected:
            split = next((name for name, ids in splits.items() if sid in ids), None)
            if split is None:
                raise ValueError(f'{sid} is not in the inherited train/validation split')
            data, group = graph(graphs, sid), proposals[sid]
            source = str(group.attrs['source_prediction'])
            if source.startswith('/workspace/'):
                source = str(args.rgb_root / source[len('/workspace/'):])
            source = Path(source)
            metadata = json.loads((source / 'scene_manifest.json').read_text())
            nodes = []
            for oid, node in data['nodes'].items():
                c, size = node['center'], node['dimension']
                nodes.append(dict(pred_id=int(oid), gt_id=int(node['instance_id']), label=node['label'],
                                  bbox3d=[[float(c[i]-size[i]/2) for i in range(3)],
                                          [float(c[i]+size[i]/2) for i in range(3)]]))
            relations = [[int(s), int(o), name] for s, o, _, name in data['relationships']]
            pair_names = {}
            for s, o, name in relations:
                if (s, o) in pair_names and pair_names[s, o] != name:
                    raise ValueError(f'{sid} has conflicting single-label predicates; inspect the inherited loader')
                pair_names[s, o] = name
            view_boxes = {}
            for frame, dataset in group['kfs'].items():
                rois = dataset[:]
                view_boxes[frame] = [dict(pred_id=int(oid), box=rois[int(index), :4].tolist())
                                     for oid, index in dataset.attrs['seg2idx']]
            ground_truth = graph(gt, sid)
            out = dict(scene_id=sid, split=split, source_prediction=str(source),
                       frame_ids=metadata.get('frame_ids', [f['frame_id'] for f in metadata['frames']]),
                       classes=names['classes'], predicates=names['relationships'], nodes=nodes,
                       relationships=relations, view_boxes=view_boxes,
                       gt_relationships=[[int(s), int(o), name] for s, o, _, name in ground_truth['relationships']],
                       coordinate_frame='IGGT_native', geometry_alignment='none',
                       input_scope='inherited_GT_filtered_predicted_instance_subgraph',
                       GT_assisted_selection=bool(metadata.get('GT_assisted_selection', True)),
                       source_manifest_sha256=digest(source / 'scene_manifest.json'))
            target = args.output / f'{sid}.json'
            if target.exists() and json.loads(target.read_text()) != out:
                raise FileExistsError(f'Refusing to replace a different manifest: {target}')
            target.write_text(json.dumps(out, indent=2), encoding='utf-8')
            results.append(dict(scene_id=sid, split=split, nodes=len(nodes), positive_edges=len(relations), frames=len(out['frame_ids'])))
    (args.output / 'provenance.json').write_text(json.dumps(dict(sources=sources, scenes=results), indent=2))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
