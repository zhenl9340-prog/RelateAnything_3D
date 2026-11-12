"""Set the verified node/edge/triplet page as the local viewer entry."""
from .multiscene import ROOT,read

root=ROOT/'outputs/adapt3d/comparison-20261029-01/web'
index=read(root/'objects/data/index.json')
assert len(index['scenes'])==46 and index['checks']['unchanged_relation_results']
assert index['checks']['object_readout_without_retraining']
(root/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=objects/"><title>A/B/C 节点、关系与三元组</title><a href="objects/">打开物体类别与完整三元组比较</a></html>')
print('Published predicted-node and triplet viewer; historical pages preserved.')
