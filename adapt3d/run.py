"""Bounded initial adaptation using the unchanged RA per-image loss implementation."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import time

import torch

from relsgg import RelateAnything
from relsgg.checkpoint import load_state
from relsgg.scoring import ScoreContract
from relsgg.text.student import encode_texts_student
from relsgg.training.losses import PredicateOntology
from .data import load_views
from .evaluate import evaluate_predictions
from .fusion import aggregate_records


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def common_state_fingerprint(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if name.startswith('geometry3d_adapter.'):
            continue
        digest.update(f'{name}:{value.dtype}:{tuple(value.shape)}'.encode())
        digest.update(value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


def select_training_views(all_views):
    # Upstream sigmoid loss assumes a positive slot. Preserve that loss and
    # skip only all-background training views; inference still uses all views.
    selected, excluded = [], []
    for views in all_views:
        for view in views:
            if any(target['relations'].numel() for target in view['targets']):
                selected.append(view)
            else:
                excluded.append(dict(scene_id=view['scene_id'], view_id=view['view_id'],
                                     reason='no positive relation'))
    if not selected:
        raise ValueError('Training requires at least one view with a positive relation')
    return selected, excluded


def install_training(model, scenes, student, device):
    names = scenes[0]['predicates']
    counts, reciprocals = Counter(), Counter()
    for scene in scenes:
        relations = {(s, o, p) for s, o, p in scene['relationships'] if p != 'none'}
        for s, o, p in relations:
            counts[p] += 1
            reciprocals[p] += (o, s, p) in relations
    sym = torch.tensor([reciprocals[p]/counts[p] if counts[p] else 0. for p in names])
    v = len(names)
    ontology = PredicateOntology(names, torch.eye(v), torch.zeros(v, v), sym, torch.zeros(v, v, dtype=torch.bool))
    model.install_losses(ontology)
    classes = scenes[0]['classes']
    embeddings = encode_texts_student(classes, student, templates=['{p}'], device=device)
    model.set_object_vocabulary(classes, embeddings)
    # API.set_vocabulary seals the gate for inference; training must unseal it.
    model.vocab_head.is_reparameterized = False
    return dict(predicate_counts=dict(counts), symmetry=sym.tolist(), synonyms='identity',
                negative_log_weights='zero; inherited single-label support protocol',
                losses='unchanged RA: nce, object, swap, sigmoid, background, geometry, relatedness')


def cache_features(model, views, device):
    model.eval()
    with torch.no_grad():
        for view in views:
            image = view['image'].to(device)
            view['features'] = model.backbone.extract(model.backbone.preprocess(image)).detach().cpu()


def forward_view(model, view, device, geometry, training=False):
    kwargs = dict(images=view['image'].to(device), boxes=view['boxes'].to(device),
                  box_counts=torch.full((view['boxes'].shape[0],), view['boxes'].shape[1],
                                        dtype=torch.long, device=device),
                  precomputed_features=view['features'].to(device))
    if geometry:
        kwargs.update(boxes3d=view['boxes3d'].to(device), scene_scale=view['scene_scale'].to(device))
    if training:
        kwargs['targets'] = [{key: value.to(device) for key, value in target.items()} for target in view['targets']]
    return model(**kwargs)


@torch.no_grad()
def infer_scene(model, views, device, geometry):
    model.eval()
    records = []
    for view in views:
        out = forward_view(model, view, device, geometry)
        valid = out['valid_mask'][0]
        ids = view['global_ids'].to(device)
        pairs = torch.stack([ids[out['sub_idx'][0, valid]], ids[out['obj_idx'][0, valid]]], -1)
        records.append(dict(scene_id=view['scene_id'], view_id=view['view_id'], pair_ids=pairs,
                            logits=out['logits'][0, valid], pair_logits=out['pair_logits'][0, valid]))
    return aggregate_records(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, nargs='+', required=True)
    parser.add_argument('--validation', type=Path, nargs='*', default=[])
    parser.add_argument('--upstream', type=Path, default=Path('/mnt/nfs_a/lingzhen/SSG/RelateAnything'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=160)
    parser.add_argument('--eval-every', type=int, default=40)
    parser.add_argument('--max-seconds', type=int, default=600)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--geometry-lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=2021)
    parser.add_argument('--mode', choices=['2d', '3d'], default='3d')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.steps < 0 or args.eval_every < 1 or args.max_seconds < 1:
        parser.error('Invalid training budget')
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    paths = args.train + args.validation
    scenes = [json.loads(p.read_text()) for p in paths]
    for scene in scenes:
        if scene['classes'] != scenes[0]['classes'] or scene['predicates'] != scenes[0]['predicates']:
            raise ValueError('All manifests must use the same ordered vocabulary')
    if any(s['split'] != 'train' for s in scenes[:len(args.train)]):
        raise ValueError('Training requires train manifests')
    if any(s['split'] != 'validation' for s in scenes[len(args.train):]):
        raise ValueError('Validation requires validation manifests')
    if len({s['scene_id'] for s in scenes}) != len(scenes):
        raise ValueError('Repeated scene or train/validation overlap')
    all_views = [load_views(p) for p in paths]
    if any(not v for v in all_views):
        raise ValueError('A scene has no valid co-visible object pair')
    train_views, excluded_train_views = select_training_views(all_views[:len(args.train)])
    checkpoint = args.upstream / 'checkpoints/relsgg-vits16plus/model.pth'
    api = RelateAnything.from_checkpoint(str(checkpoint), predicates=scenes[0]['predicates'], device=args.device, strict=True)
    model = api.model
    # Retain the original score formula, but do not reuse 2D fitted calibration.
    model.set_score_contract(ScoreContract())
    model.backbone.requires_grad_(False)
    for views in all_views:
        cache_features(model, views, args.device)
    provenance = dict(arguments={k: str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v for k, v in vars(args).items()},
                      upstream_commit='197ac47d645f106e8beb79e49a3f62b91fcbe91f',
                      manifest_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                      views=[dict(scene_id=s['scene_id'], frame_ids=[v['view_id'] for v in views],
                                  objects_per_view=[len(v['global_ids']) for v in views]) for s, views in zip(scenes, all_views)],
                      candidate_budgets=dict(geometry=model.sampler.geo_budget, final=model.sampler.final_budget),
                      coordinate_frame='IGGT_native', backbone_frozen=True,
                      excluded_training_views=excluded_train_views,
                      training_scope='finite diagnostic; not a generalization benchmark',
                      torch=torch.__version__, device=args.device, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
    save_json(args.output / 'provenance.json', provenance)
    def evaluate(tag, use_geometry):
        summary = {}
        for scene, views in zip(scenes, all_views):
            fused = infer_scene(model, views, args.device, use_geometry)
            scores = model.score_contract.scores(fused['logits'].float(), fused['pair_logits'].float())
            metrics, graph = evaluate_predictions(scene, fused, scores)
            coview = {(s, o) for v in views for s in v['global_ids'].tolist() for o in v['global_ids'].tolist() if s != o}
            metrics.update(n_coview_pairs=len(coview), split=scene['split'])
            summary[scene['scene_id']] = metrics
            save_json(args.output / f'{tag}-{scene["scene_id"]}-graph.json', graph)
        save_json(args.output / f'{tag}-metrics.json', summary)
        print(json.dumps(dict(stage=tag, metrics=summary)), flush=True)
        return summary
    evaluate('original', False)
    geometry = args.mode == '3d'
    if geometry:
        model.enable_geometry3d()
    supervision = install_training(model, scenes[:len(args.train)], api.text_student, args.device)
    save_json(args.output / 'supervision.json', supervision)
    provenance['common_initial_state_sha256'] = common_state_fingerprint(model)
    provenance['training_rng_seed'] = args.seed
    save_json(args.output / 'provenance.json', provenance)
    head, added = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (added if name.startswith('geometry3d_adapter.') else head).append(parameter)
    groups = [dict(params=head, lr=args.lr)]
    if added:
        groups.append(dict(params=added, lr=args.geometry_lr))
    optimizer = torch.optim.AdamW(groups)
    step, first_gradient, last_loss = 0, None, None
    # Adapter initialization consumes RNG. Reset here so matched 2D/3D runs
    # start training with the same dropout/augmentation/sampling RNG state.
    torch.manual_seed(args.seed)
    training_started = time.monotonic()
    with (args.output / 'loss.jsonl').open('w', buffering=1) as log:
        while step < args.steps and time.monotonic() - training_started < args.max_seconds:
            model.train()
            model.backbone.eval()
            view = rng.choice(train_views)
            optimizer.zero_grad(set_to_none=True)
            out = forward_view(model, view, args.device, geometry, training=True)
            loss = out['loss']
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at step {step}')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(head + added, 1.0, error_if_nonfinite=True)
            if first_gradient is None:
                first_gradient = {name: float(p.grad.norm()) for name, p in model.named_parameters()
                                  if p.grad is not None and (name.startswith('geometry3d_adapter.') or name == 'vocab_head.gate_mlp.2.weight')}
                if geometry and not any(v > 0 for k, v in first_gradient.items() if 'encoder.0.weight' in k):
                    raise RuntimeError('3D geometry branch has no gradient')
                save_json(args.output / 'first_gradients.json', first_gradient)
            optimizer.step()
            step += 1
            last_loss = float(loss.detach())
            row = dict(step=step, scene_id=view['scene_id'], view_id=view['view_id'], grad_norm=float(norm),
                       seconds=time.monotonic()-training_started,
                       **{name: float(value) for name, value in out['loss_dict'].items()})
            log.write(json.dumps(row, allow_nan=False) + '\n')
            if step == 1 or step % args.eval_every == 0:
                print(json.dumps(row), flush=True)
                evaluate(f'step-{step:04d}', geometry)
    final_metrics = evaluate('final', geometry)
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    saved = dict(model=state, geometry3d=geometry, predicates=scenes[0]['predicates'],
                 object_classes=scenes[0]['classes'], step=step, source_checkpoint=str(checkpoint), provenance=provenance)
    torch.save(saved, args.output / 'adapted.pt')
    before = infer_scene(model, all_views[0], args.device, geometry)
    restored = RelateAnything.from_checkpoint(str(checkpoint), predicates=scenes[0]['predicates'], device=args.device, strict=True).model
    if geometry:
        restored.enable_geometry3d()
    load_state(restored, torch.load(args.output / 'adapted.pt', map_location='cpu', weights_only=False)['model'], strict=True)
    restored.vocab_head.is_reparameterized = False
    restored.set_score_contract(ScoreContract())
    after = infer_scene(restored, all_views[0], args.device, geometry)
    for key in ['pair_ids', 'logits', 'pair_logits']:
        torch.testing.assert_close(before[key], after[key], rtol=1e-5, atol=1e-6)
    report = dict(completed=True, steps=step, requested_steps=args.steps,
                  budget_exhausted=step < args.steps, last_loss=last_loss, reload_verified=True,
                  first_gradients=first_gradient, seconds=time.monotonic()-started,
                  peak_cuda_memory_mib=torch.cuda.max_memory_allocated()/2**20 if args.device.startswith('cuda') else None,
                  metrics=final_metrics)
    save_json(args.output / 'result.json', report)
    print(json.dumps(dict(stage='complete', **report)), flush=True)


if __name__ == '__main__':
    main()
