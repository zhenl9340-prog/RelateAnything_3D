# 固定朝向 A/B/C 比较结果（2026-10-29）

已完成六场景比较。3RScan RGB 顺时针 90°，二维框和展示 mask 同步；MetaCam 保持原方向。IGGT 原生三维坐标没有旋转或重力对齐。

结果目录：`/mnt/nfs_a/lingzhen/SSG/RelateAnything_3D/outputs/adapt3d/upright-20261029-01`。网页：<http://127.0.0.1:18787/upright/>；依赖 gpu-79 服务及本地 SSH 转发。

## 比较条件

- A：原 RelateAnything 发布权重，未微调。
- B：原二维模型，从发布权重在转正后的同一个公开训练场景重新训练 160 步。
- C：同样训练 160 步，加入既有最小三维几何残差分支。本轮没有新增模型结构。
- 初始公共权重、种子 2021、选帧顺序、训练步数、损失及共同参数学习率保持一致。检查点严格重载通过。
- 六个场景内 A/B/C 的 RGB、二维实例框、实例 ID、词表、评估标签一致，并保存输入指纹。候选对筛选仍由各模型执行，预算相同；未覆盖的标注正关系计为未命中。
- 保留全部 8 个关系候选及训练标签，包括 same part；仅拆分统计，未删除候选来提高分数。

## 主结果

下表为跨帧融合后有向实例对的 Top-1 语义正关系召回，排除 same part，不设分数阈值：分子是关系词及有向实例对都正确的条数，分母是当前输入实例上的标注语义正关系条数。此口径不是官方全场景 SGDet R@K。

| 场景 | A 命中/标注 | B 命中/标注 | C 命中/标注 |
|---|---:|---:|---:|
| 3RScan 训练 0cac7580 | 10/15 (66.7%) | 15/15 (100%) | 15/15 (100%) |
| 3RScan 验证 0ad2d386 | 5/8 (62.5%) | 3/8 (37.5%) | 3/8 (37.5%) |
| MetaCam meeting（混合标注） | 1/11 (9.1%) | 3/11 (27.3%) | 3/11 (27.3%) |
| MetaCam conference_a（草稿） | 7/18 (38.9%) | 7/18 (38.9%) | 7/18 (38.9%) |
| MetaCam conference_b（草稿） | 0/18 | 1/18 (5.6%) | 1/18 (5.6%) |
| MetaCam robot_lobby（草稿） | 0/2 | 0/2 | 0/2 |

same part 单列：训练 A 0/18、B 18/18、C 18/18；验证 A 0/2、B 2/2、C 2/2。MetaCam 没有此类标注，显示 N/A，不能解释为准确率 0。

meeting 中仅用户确认的 8 条关系：A 1/8，B/C 3/8。其余 3 条为辅助草稿；其他实机场景均为辅助草稿。MetaCam 未参与训练，未知关系对不作为负例计分。上述草稿结果只能用于诊断。

完整场景 GT 另列，按映射后的 GT 有向事实去重：训练 A/B/C 均 2/40；验证 A 4/13、B/C 2/13。当前实例与选帧的最大可达覆盖分别为 2/40、5/13，不能与输入子图召回混淆。

当前没有观察到 C 相对 B 的召回增益。训练满分伴随验证下降，且只有一个训练场景，不能据此宣称泛化改善。Top-1 命中也不等于高置信预测：阈值 0.5 时，四个实机场景中三个模型的已标注正关系均无命中。网页阈值会改变阈值精确率/召回及展示，不改变主 Top-1 数字。

## 输入与标注来源

公开数据：既有 RGB2SSG `outputs/comparison20/data/iggt/proposals.h5` 的 IGGT 实例 ROI；`relationships.h5` 及既有 IGGT→GT 映射提供监督，沿用既有 GT 匹配筛选。不是 YOLO 检测，也没有重新人工画框。

实机输入：`RGB2SSG/deliverables/MetaCam_Showcase_20261026/scenes/<scene>/instances/input_pixel_labels.npy` 的 IGGT mask 外接框及既有选帧。保留所有几何/ROI 有效实例，不按关系标签挑节点。

实机标注：`RGB2SSG/metacam_sg_comparison/multiscene_20261026/dataset_v1/<scene>/annotation.json`。网页逐场景显示文件路径和人工确认/草稿性质。

## same part 的来源与可预测性

需要区分原始对象级 3DSSG 标注和预测分割片段协议。SceneGraphFusion 为映射到同一个 GT 对象的不同片段引入 same part；官方后续 [3DSSG 数据处理代码](https://github.com/ShunChengWu/3DSSG/blob/main/data_processing/gen_data.py)在非 GT 分割模式追加 SAMEPART 并生成片段关系。这与我们继承的 20/8 适配用途一致。[SceneGraphFusion 原论文，第 5 节](https://openaccess.thecvf.com/content/CVPR2021/papers/Wu_SceneGraphFusion_Incremental_3D_Scene_Graph_Prediction_From_RGB-D_Sequences_CVPR_2021_paper.pdf)。不能笼统地说所有官方 3DSSG 相关协议都没有 same part。

[RelateAnything 官方默认词表](https://github.com/Maelic/RelateAnything/blob/main/relsgg/vocabulary.py)没有 same part，part of 的语义也不等同。检查本地发布权重随附的 19,103 名称 predicate_embeddings.npz 和部署的 243 名称 predicate_bank.npz，同样没有精确字符串 same part；这不能证明所有原始训练标注中从未出现近义表达。

RA 使用开放词表的文本条件预测，支持传入关系词（[官方架构说明](https://github.com/Maelic/RelateAnything/blob/main/docs/architecture.md)）。本实验确实向 A/B/C 都传入了 same part，因此输出空间包含它。默认词表没有，不代表结构上必然预测不出；A 是该词的零样本尝试，B/C 则有本地片段关系监督。它的任务语义偏实例合并，故独立计分。

## 验证与最小变动

远端测试：151 passed，4 skipped。JS 核心统计：4 passed。浏览器逐一核验六场景的分子分母、方向、来源、阈值、证据帧切换、mask、未知标签以及移动端宽度，无浏览器错误。新旧导出入口均保留；原始未转正结果不覆盖。

独立审查发现旧导出入口缺少新 counts 字段和 provenance.css；已增加回归测试，先复现失败，再修复并通过全套测试。本轮主要变更为输入方向字段、统计与可视化；既有模型结构补丁保持不变。
