"""Point the existing local viewer at the completed upright comparison."""
import json
from pathlib import Path
import shutil

root = Path('/mnt/nfs_a/lingzhen/SSG/RelateAnything_3D/outputs/adapt3d/comparison-20261029-01/web')
index_path = root / 'upright/data/index.json'
index = json.loads(index_path.read_text())
assert len(index['scenes']) == 6 and index['checks']['matched_inputs_all_scenes']
index['protocol']['fixed_orientation'] = True
index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2))
legacy = root / 'legacy.html'
if not legacy.exists():
    shutil.copy2(root / 'index.html', legacy)
(root / 'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=upright/"><title>A/B/C 固定朝向比较</title><a href="upright/">打开固定朝向比较</a></html>')
print('Upright viewer published; historical entry preserved.')
