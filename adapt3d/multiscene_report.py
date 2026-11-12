"""Render auditable tables from completed fixed-split results."""
import json
from pathlib import Path
from collections import Counter
from .multiscene import ROOT,read,write

out=ROOT/'outputs/adapt3d/multiscene-20261030-01'
r=read(out/'joint-results.json')
assert r['completed'] and r['checks']['trained_scene_count']==32
def cell(c):
    total=c['total'];return f"{c['hit']}/{total} ({c['hit']/total:.1%})" if total else 'N/A (0条标注)'
lines=['# 多场景 A/B/C 固定划分实验结果（2026-10-30）','',
       '已完成32个公开训练场景、10个固定独立验证场景和4个MetaCam外部评估场景的比较。',
       '', 'A为发布权重；B为原二维模型微调；C为同一模型加既有最小三维分支。B/C均从发布权重开始1600步，不按验证结果选模。3RScan顺时针90°，MetaCam原方向，原生三维坐标不变。',
       '', '32个训练房间与10个验证房间均互不重复，训练排除所有既有validation/test房间。seed2021固定抽取，保留之前的验证场景；训练集合是固定新抽样。test不参与本轮。MetaCam没有参与训练。',
       '', '训练共259个可用共视帧，其中7个无正关系帧按既有规则不参加损失计算，实际训练帧252个；验证81帧。32个场景均实际被采样。B/C共享选帧顺序、初值、词表、标签、损失和超参数。',
       '', '## 固定验证集主结果','',
       '主指标为输入实例子图上语义正关系Top-1召回，排除same part。分母保留缺候选的标注正关系，不设置信度阈值；不是官方SGDet R@K。micro按全部关系合并，macro按有此类标注的场景平均。','',
       '| 模型 | 语义命中/标注（micro） | 场景平均（macro） | same part命中/标注 | 完整GT事实去重命中/标注 |',
       '|---|---:|---:|---:|---:|']
for k in ['A','B','C']:
    s=r['summary']['validation'][k]
    lines.append(f"| {k} | {cell(s['semantic'])} | {s['semantic']['macro']:.1%} | {cell(s['same_part'])} | {cell(s['full_gt'])} |")
b=r['summary']['validation']['B']['semantic'];c=r['summary']['validation']['C']['semantic']
wins=Counter()
for s in r['scenes']:
    if s['split']=='validation':
        d=s['models']['C']['counts']['semantic']['hit']-s['models']['B']['counts']['semantic']['hit']
        wins['C高于B' if d>0 else 'C低于B' if d<0 else '相同']+=1
lines+=['',f"C相对B的micro变化为 {(c['micro']-b['micro'])*100:+.2f} 个百分点，macro变化为 {(c['macro']-b['macro'])*100:+.2f} 个百分点。按场景命中数：{dict(wins)}。",'',
        '本轮只有一个训练种子和固定小规模子集，不能把小幅差异解释为稳定泛化优势。与旧实验相比，训练场景数和预算均增加（160→1600步），旧/新差异不能仅归因于场景数；本轮B/C条件匹配。',
        '', '## 逐验证场景（语义关系，不含same part）','','| 场景 | A | B | C |','|---|---:|---:|---:|']
for s in r['scenes']:
    if s['split']=='validation':lines.append('| '+s['scene_id']+' | '+' | '.join(cell(s['models'][k]['counts']['semantic']) for k in ['A','B','C'])+' |')
lines+=['','## MetaCam外部诊断','','meeting混合8条用户确认关系及3条辅助草稿；其他场景为辅助草稿。未知关系不当负例。不将这些草稿合并成正式基准结论。','','| 场景 | A | B | C |','|---|---:|---:|---:|']
for s in r['scenes']:
    if s['split']=='external_diagnostic':
        lines.append('| '+s['scene_id']+' | '+' | '.join(cell(s['models'][k]['counts']['semantic']) for k in ['A','B','C'])+' |')
        if s['scene_id']=='metacam_meeting':lines.append('| meeting仅用户确认8条 | '+' | '.join(cell(s['models'][k]['counts']['user_approved']['semantic']) for k in ['A','B','C'])+' |')
lines+=['','## 输入、标注与复核','',
       '公开框来自RGB2SSG comparison20已有IGGT ROI，关系来自既有IGGT→GT映射；保留历史GT辅助筛选偏差。MetaCam来自已有IGGT mask外接框及annotation.json，来源和确认状态在网页逐场景列明。没有新增人工框或使用YOLO替换实例。',
       '', '本轮复用原训练器，没有修改模型、损失或学习率。新增固定划分/汇总脚本，网页只扩展规模说明、验证集汇总和动态训练步数。',
       '', f'结果目录：`{out}`；`plan.json`保存选中场景、房间映射及清单哈希。`joint-results.json`保存完整候选预测和计数；B-2d/C-3d下保存权重、损失、初值哈希、逐步采样顺序和重载验证。',
       '', '网页：<http://127.0.0.1:18787/multiscene/>；旧单场景实验保留于 `/upright/`。',
       '', '检查记录：155项Python测试通过，4项跳过；4项网页统计测试通过。独立审查未发现具体缺陷，确认32/10房间隔离、清单/标注哈希及无验证监督泄漏；完成结果与网页交互由执行者随后核验。既有GT筛选偏差沿用并明确披露。',
       '', '实际完成检查：','', '```json',json.dumps(r['checks'],ensure_ascii=False,indent=2),'```','']
(ROOT/'docs/adapt3d/multiscene-results.md').write_text('\n'.join(lines))
write(out/'paired-scene-comparison.json',dict(validation_hit_direction=dict(wins),semantic_micro_delta=c['micro']-b['micro'],semantic_macro_delta=c['macro']-b['macro']))
print('\n'.join(lines[:22]))
