"""Switch the local viewer entry after the complete multi-scene export."""
from pathlib import Path
import json

root=Path('/mnt/nfs_a/lingzhen/SSG/RelateAnything_3D/outputs/adapt3d/comparison-20261029-01/web')
index=json.loads((root/'multiscene/data/index.json').read_text())
assert len(index['scenes'])==46 and index['checks']['steps']==1600
assert index['checks']['both_reload_verified'] and index['checks']['room_disjoint']
page=root/'multiscene/index.html'
html=page.read_text()
link='<a href="../upright/">历史：单场景160步</a>'
if link not in html:html=html.replace('<div class="local">','<div class="local">'+link)
page.write_text(html)
(root/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=multiscene/"><title>A/B/C 多场景比较</title><a href="multiscene/">打开32训练/10验证场景比较</a></html>')
print('Published multi-scene viewer; previous results preserved.')
