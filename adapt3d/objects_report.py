"""Write final node/edge/triplet results without confusing GT with predictions."""
from .multiscene import ROOT,read

out=ROOT/'outputs/adapt3d/objects-20261030-01'
r=read(out/'joint-results.json');assert r['completed']
def cell(c):return f"{c['hit']}/{c['total']} ({c['hit']/c['total']:.1%})" if c['total'] else 'N/A'
lines=['# 预测节点类别、关系与完整三元组（2026-10-30）','',
 '本轮直接复用上一轮发布权重A、1600步二维微调B和1600步三维适配C。固定32训练/10验证/4实机集合不变；没有重训，没有新增可学习参数。',
 '', '## RelateAnything本身的能力','',
 '官方核心接口接收RGB和框，输出关系，不输出物体类别；类别文本对齐用于训练。此前将物体对齐辅助损失解释成现成的推理分类头不够准确。[官方架构说明](https://github.com/Maelic/RelateAnything/blob/main/docs/architecture.md)和[官方模型实现](https://github.com/Maelic/RelateAnything/blob/main/relsgg/model/relsgg.py)。',
 '', '本轮新增适配解码：复用spatial_pool和已训练sub_text_proj/obj_text_proj，各投影归一化后与统一20类文本余弦打分/原温度，等权平均两投影及实例可见视图logits，再取最高类别。A也采用同一规则。它是我们补充的解码规则，不是官方现成类别接口，也不是新分类网络。',
 '', 'B/C保存的20类W_obj已和当前类别编码逐值核对。检查点哈希在推理前后相同；逐实例GT只用于评分。缺预测不回填GT。使用原关系流程的共视帧，不增加单物体视图或改变输入筛选。三维分支仍仅作用于关系几何路径，没有新增三维物体分类分支。',
 '', '## 固定公开验证集','',
 '| 版本 | 物体Top-1 | 关系Top-1（不含same part） | 完整语义三元组 | 完整GT三元组事实去重 |',
 '|---|---:|---:|---:|---:|']
for k in ['A','B','C']:
 s=r['summary']['validation'][k]
 lines.append(f"| {k} | {cell(s['objects'])} | {cell(s['semantic'])} | {cell(s['triplet_semantic'])} | {cell(s['full_gt_triplet'])} |")
lines+=['','物体分类按固定IGGT实例匹配；完整三元组必须在同一有向实例对上同时预测正确主体类别、关系词、客体类别。不等同于包含检测/IoU匹配的官方SGDet。关系结果完整沿用上一轮，同时每模型对一个公开场景重新推理验证关系数值未变。',
 '', '| 版本 | 物体场景平均 | 关系场景平均 | 三元组场景平均 | same part三元组 |','|---|---:|---:|---:|---:|']
for k in ['A','B','C']:
 s=r['summary']['validation'][k]
 lines.append(f"| {k} | {s['objects']['macro']:.1%} | {s['semantic']['macro']:.1%} | {s['triplet_semantic']['macro']:.1%} | {cell(s['triplet_same_part'])} |")
lines+=['','## 逐验证场景：物体 / 完整语义三元组','','| 场景 | A | B | C |','|---|---:|---:|---:|']
for s in r['scenes']:
 if s['split']=='validation':
  lines.append('| '+s['scene_id']+' | '+' | '.join(cell(s['models'][k]['object_metrics']['objects'])+' / '+cell(s['models'][k]['object_metrics']['triplet_semantic']) for k in ['A','B','C'])+' |')
lines+=['','## MetaCam外部诊断','','参考节点类别继承已有标注，不能自动认定全部经过人工核验。关系meeting含8条用户确认及3条辅助草稿，其余场景为辅助草稿。未知节点GT不计对象分类；未知端点GT的三元组单列排除。已知但不在20类中的tv、ceiling等保留为未命中，不擅自合并类别。网页标出OOV数量，JSON另保存词表内子集和预测覆盖数。',
 '', '| 场景 | 已知/OOV/未知节点GT | A物体/三元组 | B物体/三元组 | C物体/三元组 |','|---|---:|---:|---:|---:|']
for s in r['scenes']:
 if s['split']=='external_diagnostic':
  o=s['models']['A']['object_metrics']['objects']
  lines.append(f"| {s['scene_id']} | {o['total']}/{o['oov_gt']}/{o['unknown_gt']} | "+' | '.join(cell(s['models'][k]['object_metrics']['objects'])+' / '+cell(s['models'][k]['object_metrics']['triplet_semantic']) for k in ['A','B','C'])+' |')
lines+=['','## 复核、局限和来源','',
 '沿用历史GT辅助筛选的IGGT实例子图，未解决实例缺失或检测准确率问题。单种子、小规模固定验证集，不能由小幅差异推断稳定优势。物体类别得分是20类内相对分数，未校准。',
 '', '独立审查发现词表维度重载后设备比较问题，真实推理复现后修复；新增回归覆盖CPU检查点缩放词表与GPU编码比较。普通文本编码CPU输出/特征GPU冲突也单独验证修复。模型本体和训练器未修改。',
 '', '额外混淆矩阵暂不制作；保存逐类准确率及全部逐节点GT/预测以便后续分析。汇总主表保留已知GT（含OOV）分母，词表内子集和覆盖数按场景保存。',
 '', f'结果：`{out}`。`joint-results.json`含物体类别logits、预测类别、GT、视图证据、三元组指标、检查点哈希及原关系预测。源划分与权重：`{r["source_comparison"]}`。',
 '', '网页：<http://127.0.0.1:18787/objects/>。旧关系比较：<http://127.0.0.1:18787/multiscene/>。','']
(ROOT/'docs/adapt3d/objects-results.md').write_text('\n'.join(lines))
print('\n'.join(lines[12:25]))
